// License: Apache 2.0. See LICENSE file in root directory.
// Copyright(c) 2026 RealSense, Inc. All Rights Reserved.

import './style.css'
import {
  findCamera,
  getConfig,
  getHostDetection,
  getHandsModel,
  getSkeletonModel,
  onDetections,
  openVideo,
  setAlignedDepth,
  setConfig,
  startStream,
  stopStream,
  type Camera,
  type Detections,
  type Hands,
  type HostModel,
  type Resolution,
  type Skeletons,
} from './api'
import { icon, renderIcons } from './icons'
import { People } from './people'
import { Pipeline } from './pipeline'
import { UsageCard } from './usage'
import { DISTANCE_BANDS, UNKNOWN_COLOR, drawFrame, drawHands, drawMap, drawSkeletons, personAt } from './render'

// Same expiry as realsense-viewer: older detections are dropped, so a stalled detector blurs everything
const STALE_MS = 200

renderIcons()

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const video = $<HTMLVideoElement>('video')
const depthVideo = $<HTMLVideoElement>('depth-video')
const canvas = $<HTMLCanvasElement>('canvas')
const ctx = canvas.getContext('2d')!
const mapCanvas = $<HTMLCanvasElement>('map')
const startBtn = $<HTMLButtonElement>('start')
const statsEl = $('stats')

type State = 'idle' | 'starting' | 'streaming' | 'error'
function setState(state: State, text: string) {
  $('status').dataset.state = state
  $('status-text').textContent = text
  const streaming = state === 'streaming'
  startBtn.classList.toggle('streaming', streaming)
  startBtn.innerHTML = icon(streaming ? 'stop' : 'play', 22)
  const label = streaming ? 'Stop streaming' : 'Start streaming'
  startBtn.title = label
  startBtn.setAttribute('aria-label', label)
  startBtn.disabled = state === 'starting'
  canvas.hidden = !streaming
  $('placeholder').hidden = streaming
}

function showError(message: string | null) {
  const el = $('error')
  el.hidden = !message
  el.textContent = message ?? ''
}

// Tracking, velocity, smoothing, the skeleton and hands run on the server; the others only change what this page draws
type Toggle =
  | 'blur' | 'depthBg' | 'boxes' | 'stats' | 'com' | 'skeleton' | 'hands' | 'tracking' | 'velocity' | 'smoothing' | 'map' | 'depth' | 'pipeline' | 'usage'
const toggles: Record<Toggle, boolean> = {
  blur: false,
  depthBg: true,
  boxes: true,
  stats: true,
  com: true,
  skeleton: false,
  hands: false,
  tracking: true,
  velocity: true,
  smoothing: true,
  map: true,
  depth: true,
  pipeline: true,
  usage: true,
}
// Bumped when the defaults change, so everyone starts from the new ones
const TOGGLES_KEY = 'person-tracker-toggles-v2'
try {
  Object.assign(toggles, JSON.parse(localStorage.getItem(TOGGLES_KEY) ?? '{}'))
} catch {
  /* storage unavailable: keep defaults */
}

for (const name of Object.keys(toggles) as Toggle[]) {
  const btn = document.querySelector<HTMLButtonElement>(`[data-toggle="${name}"]`)!
  const sync = () => btn.setAttribute('aria-pressed', String(toggles[name]))
  sync()
  btn.onclick = () => {
    toggles[name] = !toggles[name]
    sync()
    statsEl.hidden = !toggles.stats
    showMap()
    if (name === 'skeleton' || name === 'hands') showCompute()
    if (['tracking', 'velocity', 'smoothing', 'skeleton', 'hands'].includes(name)) applyServerConfig()
    syncVelocityToggle()
    try {
      localStorage.setItem(TOGGLES_KEY, JSON.stringify(toggles))
    } catch {
      /* ignore */
    }
  }
}
statsEl.hidden = !toggles.stats

// Minimum detection confidence: the server's threshold, so boxes, stats and tracking agree
const minScore = $<HTMLInputElement>('min-score')
try {
  minScore.value = localStorage.getItem('person-tracker-min-score') ?? minScore.value
} catch {
  /* storage unavailable: keep the default */
}
const showMinScore = () => ($('min-score-value').textContent = `${minScore.value}%`)
showMinScore()
let minScoreTimer = 0
minScore.oninput = () => {
  showMinScore()
  clearTimeout(minScoreTimer)
  minScoreTimer = window.setTimeout(() => {
    try {
      localStorage.setItem('person-tracker-min-score', minScore.value)
    } catch {
      /* ignore */
    }
    applyServerConfig()
  }, 150)
}

/** Draw the top-down map card, its canvas kept at the card's on-screen size. */
function renderMap(d: Detections | null) {
  const w = Math.round(mapCanvas.clientWidth * devicePixelRatio)
  const h = Math.round(mapCanvas.clientHeight * devicePixelRatio)
  if (!w || !h) return
  if (mapCanvas.width !== w || mapCanvas.height !== h) {
    mapCanvas.width = w
    mapCanvas.height = h
  }
  drawMap(mapCanvas.getContext('2d')!, d?.persons ?? [], d?.image ?? null)
}

const usage = new UsageCard($('usage'))
const pipeline = new Pipeline($('pipeline'))
function showMap() {
  $('map-card').hidden = !toggles.map
  $('depth-card').hidden = !toggles.depth
  $('pipeline-card').hidden = !toggles.pipeline
  $('usage-card').hidden = !toggles.usage
  usage.show(toggles.usage)
  $('side').hidden = !toggles.map && !toggles.depth && !toggles.pipeline
  renderMap(null)
}
showMap()

const swatch = (c: string, label: string) =>
  `<span><b style="border-color:${c};background:${c}33"></b>${label}</span>`
$('legend').innerHTML =
  DISTANCE_BANDS.map(([, c, label]) => swatch(c, label)).join('') + swatch(UNKNOWN_COLOR, 'Unknown')

let latest: { d: Detections; at: number } | null = null
let latestSkeletons: { s: Skeletons; at: number } | null = null
let latestHands: { h: Hands; at: number } | null = null
let session: {
  deviceId: string
  cam: Camera
  depthMode: DepthMode
  align: Where
  res: string
  close: () => void
} | null = null

// Color + depth resolution: 1280x720 unless the user picked another
const resolutionEl = $<HTMLSelectElement>('resolution')
const resKey = (r: Resolution) => `${r.width}x${r.height}`
let wantedRes = '1280x720'
try {
  wantedRes = localStorage.getItem('person-tracker-resolution') ?? wantedRes
} catch {
  /* storage unavailable: keep the default */
}
function showResolutions(cam: Camera) {
  resolutionEl.innerHTML = cam.resolutions
    .map((r) => `<option value="${resKey(r)}">${r.width} × ${r.height}</option>`)
    .join('')
  resolutionEl.value = cam.resolutions.some((r) => resKey(r) === wantedRes) ? wantedRes : resKey(cam.resolutions[0])
  resolutionEl.disabled = false
}
const chosenResolution = (cam: Camera) =>
  cam.resolutions.find((r) => resKey(r) === resolutionEl.value) ?? cam.resolutions[0]
resolutionEl.onchange = () => {
  wantedRes = resolutionEl.value
  try {
    localStorage.setItem('person-tracker-resolution', wantedRes)
  } catch {
    /* ignore */
  }
  if (session && session.res !== wantedRes) restart()
}
// Where depth alignment and person detection (with its distance and center of mass) run: on the camera, or
// on this host to show what the camera saves it. Switching restarts the stream: alignment can change only
// while depth is stopped, and host detection drops the camera's detection stream.
type Where = 'camera' | 'host'
const COMPUTE_KEY = 'person-tracker-compute'
const compute: { align: Where; detect: Where; device: string; skeletonDevice: string; handsDevice: string } =
  { align: 'camera', detect: 'camera', device: '', skeletonDevice: '', handsDevice: '' }
try {
  Object.assign(compute, JSON.parse(localStorage.getItem(COMPUTE_KEY) ?? '{}'))
} catch {
  /* storage unavailable: keep defaults */
}
let knownCam: Camera | null = null
let hostDetection: HostModel | null = null
let skeletonModel: HostModel | null = null
let handsModel: HostModel | null = null
const deviceEl = $<HTMLSelectElement>('host-device')
const skeletonDeviceEl = $<HTMLSelectElement>('skeleton-device')
const handsDeviceEl = $<HTMLSelectElement>('hands-device')
const skeletonOn = () => toggles.skeleton && !!skeletonModel?.available
const handsOn = () => toggles.hands && !!handsModel?.available
// What a camera cannot do is left to the host; without the model or ONNX Runtime the camera detects
const alignAt = (cam: Camera | null): Where => (cam && !cam.alignSensorId ? 'host' : compute.align)
const cameraDetects = () => knownCam?.hasDetection !== false
const detectAt = (): Where =>
  !cameraDetects() || (compute.detect === 'host' && hostDetection?.available) ? 'host' : 'camera'

function showCompute() {
  for (const row of document.querySelectorAll<HTMLElement>('[data-where]')) {
    const key = row.dataset.where as 'align' | 'detect'
    const at = key === 'align' ? alignAt(knownCam) : detectAt()
    for (const b of row.querySelectorAll<HTMLButtonElement>('button')) {
      b.setAttribute('aria-pressed', String(b.dataset.v === at))
      b.disabled =
        key === 'align'
          ? !!knownCam && (!knownCam.hasDepth || (b.dataset.v === 'camera' && !knownCam.alignSensorId))
          : b.dataset.v === 'host' ? !hostDetection?.available : !cameraDetects()
    }
  }
  const listDevices = (el: HTMLSelectElement, devices: string[] = [], wanted: string) => {
    el.innerHTML = devices.map((d) => `<option value="${d}">${d.toUpperCase()}</option>`).join('')
    el.value = devices.includes(wanted) ? wanted : (devices[0] ?? '')
  }
  // The CPU shows the load a detecting camera saves; when the host has to detect anyway, rather the faster GPU
  listDevices(deviceEl, hostDetection?.devices, compute.device || (cameraDetects() ? 'cpu' : 'gpu'))
  listDevices(skeletonDeviceEl, skeletonModel?.devices, compute.skeletonDevice)
  $('host-device-row').hidden = detectAt() !== 'host'
  listDevices(handsDeviceEl, handsModel?.devices, compute.handsDevice)
  for (const [id, model, on, title] of [
    ['skeleton', skeletonModel, skeletonOn(), "Each person's joints, found by a pose model on this host"],
    ['hands', handsModel, handsOn(), 'Hands within 1.5 m of the camera and their gesture, found by a model on this host'],
  ] as const) {
    $(`${id}-device-row`).hidden = !on
    const btn = document.querySelector<HTMLButtonElement>(`[data-toggle="${id}"]`)!
    btn.disabled = !model?.available
    btn.title = model ? (model.reason ?? title) : knownCam ? 'The server is older than this page: restart it' : 'Needs a camera'
    if (!on) pipeline.hostAi(id, null)
  }
  if (!skeletonOn()) latestSkeletons = null
  if (!handsOn()) latestHands = null
  $('compute-note').textContent = hostDetection?.available === false
    ? `Person detection on the host is unavailable: ${hostDetection.reason}.`
    : cameraDetects()
      ? 'On the host, detection runs the camera\'s own model and finds distance and center of mass the way the camera does.'
      : 'This camera does not detect persons itself, so this host does, with the model D585 cameras run.'
}

function setCompute(update: Partial<typeof compute>, needsRestart = true) {
  Object.assign(compute, update)
  try {
    localStorage.setItem(COMPUTE_KEY, JSON.stringify(compute))
  } catch {
    /* ignore */
  }
  showCompute()
  if (session) needsRestart ? restart() : applyServerConfig()
}
for (const row of document.querySelectorAll<HTMLElement>('[data-where]'))
  for (const b of row.querySelectorAll<HTMLButtonElement>('button'))
    b.onclick = () => setCompute({ [row.dataset.where!]: b.dataset.v as Where })
deviceEl.onchange = () => setCompute({ device: deviceEl.value })
skeletonDeviceEl.onchange = () => setCompute({ skeletonDevice: skeletonDeviceEl.value }, false)
handsDeviceEl.onchange = () => setCompute({ handsDevice: handsDeviceEl.value }, false)

async function loadCamera(cam: Camera) {
  knownCam = cam
  showResolutions(cam)
  ;[hostDetection, skeletonModel, handsModel] = await Promise.all(
    [getHostDetection, getSkeletonModel, getHandsModel].map((get) => get(cam.deviceId).catch(() => null)),
  )
  showCompute()
}
findCamera().then(loadCamera, () => (resolutionEl.innerHTML = '<option>No camera found</option>'))
showCompute()

// Depth always streams aligned to color (by the camera or the host), so the depth knobs only show or hide it
type DepthMode = 'none' | 'aligned'
const depthMode = (cam: Camera): DepthMode => (cam.hasDepth ? 'aligned' : 'none')

function showDepthNote(cam: Camera | null, mode: DepthMode, align: Where = 'camera') {
  $('depth-empty').hidden = mode !== 'none' && !!cam
  $('depth-note').textContent = !cam
    ? 'Near is blue, far is red.'
    : !cam.hasDepth
      ? 'This camera has no depth stream.'
      : `Aligned to the color image by the ${align}. Near is blue, far is red.`
}
showDepthNote(null, 'none')
const people = new People(showError)

// Velocity and smoothing need tracking: their toggles are greyed out while tracking is off
function syncVelocityToggle() {
  for (const name of ['velocity', 'smoothing'])
    document.querySelector(`[data-toggle="${name}"]`)!.classList.toggle('needs', !toggles.tracking)
}
syncVelocityToggle()

async function applyServerConfig(id = session?.deviceId) {
  if (!id) return
  try {
    await setConfig(id, {
      ...(await getConfig(id)),
      nms_score: Number(minScore.value),
      tracking: toggles.tracking,
      velocity: toggles.velocity,
      smoothing: toggles.smoothing,
      detection: detectAt(),
      host_device: deviceEl.value || 'cpu',
      skeleton: skeletonOn(),
      skeleton_device: skeletonDeviceEl.value || 'npu',
      hands: handsOn(),
      hands_device: handsDeviceEl.value || 'npu',
    })
  } catch (e) {
    showError((e as Error).message)
  }
}

const freshDetections = () => (latest && performance.now() - latest.at < STALE_MS ? latest.d : null)

/** The tracked person under a mouse event on the canvas, if any. */
function trackedPersonAt(e: MouseEvent) {
  const d = freshDetections()
  if (!d?.image) return null
  const r = canvas.getBoundingClientRect()
  const p = personAt(d.persons, d.image, canvas, ((e.clientX - r.left) * canvas.width) / r.width,
    ((e.clientY - r.top) * canvas.height) / r.height)
  return p?.track_id != null ? p : null
}

canvas.onmousemove = (e) => canvas.classList.toggle('taggable', !!trackedPersonAt(e))
canvas.onclick = (e) => {
  const p = trackedPersonAt(e)
  if (!p) return people.closeTagger()
  const v = canvas.parentElement!.getBoundingClientRect()
  people.openTagger(p.track_id!, p.name, { x: e.clientX - v.left, y: e.clientY - v.top })
}

// Camera movement, from the IMU: a toast while it moves, and a status line under the camera
let cameraMoving: boolean | null = null
let toastTimer = 0
function showCameraMotion(moving: boolean | null) {
  if (moving === cameraMoving) return
  cameraMoving = moving
  const imu = $('imu')
  imu.hidden = moving === null
  imu.dataset.state = moving ? 'moving' : 'steady'
  $('imu-text').textContent = moving ? 'Camera moving: speeds are relative' : 'Camera steady (IMU)'
  clearTimeout(toastTimer)
  if (moving) $('toast').hidden = false
  else toastTimer = window.setTimeout(() => ($('toast').hidden = true), 1500)
}

const fmt = (m: number | null) => (m === null ? '–' : `${m.toFixed(2)} m`)
const chip = (name: Parameters<typeof icon>[0], label: string, value: string) =>
  `<span class="chip">${icon(name, 16)}<small>${label}</small><strong>${value}</strong></span>`

function showStats(d: Detections | null) {
  const s = d?.stats
  statsEl.innerHTML =
    chip('users', 'Persons', String(s?.count ?? 0)) +
    chip('min', 'Min', fmt(s?.min_m ?? null)) +
    chip('max', 'Max', fmt(s?.max_m ?? null)) +
    chip('avg', 'Avg', fmt(s?.avg_m ?? null))
}

function render() {
  if (!session) return
  if (video.videoWidth) {
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
    }
    const fresh = freshDetections()
    const image = fresh?.image ?? { width: canvas.width, height: canvas.height }
    const depth = session.depthMode === 'aligned' ? depthVideo : null
    drawFrame(ctx, video, fresh?.persons ?? [], image, toggles, cameraMoving === true, depth)
    if (latestSkeletons && performance.now() - latestSkeletons.at < STALE_MS) drawSkeletons(ctx, latestSkeletons.s)
    if (latestHands && performance.now() - latestHands.at < STALE_MS) drawHands(ctx, latestHands.h)
    if (toggles.map) renderMap(fresh)
    if (!fresh) showStats(null)
  }
  if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(render)
  else requestAnimationFrame(render)
}

async function start(known?: Camera) {
  await stopping
  showError(null)
  setState('starting', 'Starting')
  $('device-detail').textContent = 'Looking for a camera…'
  try {
    const cam = known ?? (await findCamera())
    const mode = depthMode(cam)
    await loadCamera(cam)
    const align = alignAt(cam)
    const detect = detectAt()
    if (detect === 'host' && !hostDetection?.available)
      throw new Error(`${cam.name} does not detect persons itself, and this host cannot either: ${hostDetection?.reason ?? 'no answer from the server'}`)
    const res = chosenResolution(cam)
    const configs = cam.streams(res, mode !== 'none', detect === 'camera')
    const { width, height } = res
    $('device-name').textContent = cam.name
    $('device-image').hidden = !/d585/i.test(cam.name) // product picture, when we have one
    $('device-detail').textContent = `Color ${width}×${height}${mode === 'none' ? '' : ' + depth'} @ ${configs[0].framerate} fps`
    await applyServerConfig(cam.deviceId) // before the stream, so the first frames go where they should
    if (cam.alignSensorId && mode !== 'none') await setAlignedDepth(cam.deviceId, cam.alignSensorId, align === 'camera')
    await startStream(cam.deviceId, configs, mode !== 'none' && align === 'host' ? 'color' : undefined)
    const unsubscribe = onDetections(cam.deviceId, (d) => {
      latest = { d, at: performance.now() }
      showStats(d)
      showCameraMotion(d.camera_moving)
      pipeline.update(d, toggles)
    }, (s) => {
      if (!skeletonOn()) return // one last event after switching off
      latestSkeletons = { s, at: performance.now() }
      pipeline.hostAi('skeleton', { count: s.skeletons.length, ms: s.skeleton_ms, device: s.skeleton_device })
    }, (h) => {
      if (!handsOn()) return
      latestHands = { h, at: performance.now() }
      pipeline.hostAi('hands', { count: h.hands.length, ms: h.hands_ms, device: h.hands_device })
    })
    const closers: (() => void)[] = []
    try {
      closers.push(await openVideo(cam.deviceId, video))
      if (mode !== 'none') closers.push(await openVideo(cam.deviceId, depthVideo, 'depth'))
    } catch (e) {
      closers.forEach((c) => c())
      unsubscribe()
      await stopStream(cam.deviceId).catch(() => {})
      throw e
    }
    session = {
      deviceId: cam.deviceId,
      cam,
      depthMode: mode,
      align,
      res: resKey(res),
      close: () => {
        unsubscribe()
        closers.forEach((c) => c())
      },
    }
    showDepthNote(cam, mode, align)
    people.follow(cam.deviceId)
    await video.play().catch(() => {})
    if (mode !== 'none') await depthVideo.play().catch(() => {})
    setState('streaming', 'Streaming')
    pipeline.start(cam.name, {
      color: `${width}×${height} @ ${configs[0].framerate} fps`,
      depth: mode,
      align,
      detect,
      device: deviceEl.value,
      imu: configs.some((c) => c.stream_type === 'gyro'),
    })
    render()
  } catch (e) {
    setState('error', 'Error')
    showError((e as Error).message)
  }
}

async function stopNow() {
  if (!session) return
  const { deviceId, cam, depthMode: mode, align, close } = session
  session = null
  latest = latestSkeletons = latestHands = null
  close()
  people.follow(null)
  showCameraMotion(null)
  depthVideo.srcObject = null
  showDepthNote(null, 'none')
  pipeline.idle()
  setState('idle', 'Idle')
  renderMap(null)
  showStats(null)
  await stopStream(deviceId).catch((e) => {
    setState('error', 'Error')
    showError(e.message)
  })
  // Leave the camera as we found it: other apps expect unaligned depth
  if (mode === 'aligned' && align === 'camera') await setAlignedDepth(deviceId, cam.alignSensorId!, false).catch(() => {})
}

// A stop finishes its server calls after the page already shows Idle; a start waits for them, or its camera
// settings would race the stop's
let stopping: Promise<void> = Promise.resolve()
const stop = () => (stopping = stopping.then(stopNow))

startBtn.onclick = () => (session ? stop() : start())

async function restart() {
  const cam = session?.cam
  await stop()
  await start(cam)
}
window.addEventListener('pagehide', () => {
  if (session) navigator.sendBeacon(`/api/v1/devices/${session.deviceId}/stream/stop`)
})

setState('idle', 'Idle')
showStats(null)
