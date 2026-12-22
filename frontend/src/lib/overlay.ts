/** Canvas landmark visualisation for the live camera preview. */

export interface OverlayPoint {
  x: number;
  y: number;
}

export interface OverlayInput {
  hands: Array<{ landmarks: OverlayPoint[] }>;
  pose: OverlayPoint[] | null;
  face: OverlayPoint[] | null;
}

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const POSE_CONNECTIONS: Array<[number, number]> = [
  [11, 12],
  [11, 13], [13, 15],
  [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [7, 11], [8, 12],
];

const FACE_EYE_A: Array<[number, number]> = [[0, 4], [4, 2], [2, 5], [5, 0]];
const FACE_EYE_B: Array<[number, number]> = [[1, 6], [6, 3], [3, 7], [7, 1]];
const FACE_MOUTH: Array<[number, number]> = [[12, 14], [14, 13], [13, 15], [15, 12], [12, 13]];
const FACE_OVAL: Array<[number, number]> = [[16, 11], [11, 17], [17, 10], [10, 16]];
const POSE_DOTS = [0, 7, 8, 11, 12, 13, 14, 15, 16];
const FACE_DOTS = [0, 1, 8, 10, 11];

function visible(p: OverlayPoint | undefined | null): p is OverlayPoint {
  return !!p && Number.isFinite(p.x) && Number.isFinite(p.y) && p.x > -0.25 && p.x < 1.25 && p.y > -0.25 && p.y < 1.25;
}

function drawConnections(
  ctx: CanvasRenderingContext2D,
  pts: OverlayPoint[],
  connections: Array<[number, number]>,
  width: number,
  height: number,
  color: string,
  lineWidth: number,
): void {
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  for (const [a, b] of connections) {
    const pa = pts[a];
    const pb = pts[b];
    if (!visible(pa) || !visible(pb)) continue;
    ctx.moveTo(pa.x * width, pa.y * height);
    ctx.lineTo(pb.x * width, pb.y * height);
  }
  ctx.stroke();
}

function drawDots(
  ctx: CanvasRenderingContext2D,
  pts: OverlayPoint[],
  indices: number[],
  width: number,
  height: number,
  color: string,
  radius: number,
): void {
  ctx.fillStyle = color;
  for (const i of indices) {
    const p = pts[i];
    if (!visible(p)) continue;
    ctx.beginPath();
    ctx.arc(p.x * width, p.y * height, radius, 0, Math.PI * 2);
    ctx.fill();
  }
}

/**
 * Draw landmarks in raw (unmirrored) video coordinates. The canvas element is
 * mirrored with CSS, exactly like the video element, so they stay aligned.
 */
export function drawOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  input: OverlayInput | null,
): void {
  ctx.clearRect(0, 0, width, height);
  if (!input) return;

  const unit = Math.min(width, height);
  const u = unit / 720;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.shadowColor = 'rgba(0, 0, 0, 0.85)';
  ctx.shadowBlur = 6 * u;

  // Face mesh (compact keys): soft red/gold wireframe.
  if (input.face && input.face.length >= 18) {
    const f = input.face;
    ctx.globalAlpha = 0.9;
    ctx.shadowColor = 'rgba(255, 76, 92, 0.8)';
    ctx.shadowBlur = 10 * u;
    for (const set of [FACE_EYE_A, FACE_EYE_B, FACE_MOUTH]) {
      drawConnections(ctx, f, set, width, height, 'rgba(255, 125, 135, 0.95)', 2.2 * u);
    }
    ctx.globalAlpha = 0.5;
    drawConnections(ctx, f, FACE_OVAL, width, height, 'rgba(255, 190, 110, 0.8)', 1.5 * u);
    drawDots(ctx, f, FACE_DOTS, width, height, '#ffd9a0', 2.4 * u);
  }

  // Upper-body pose: gold skeleton.
  if (input.pose && input.pose.length >= 25) {
    const p = input.pose;
    ctx.globalAlpha = 0.95;
    ctx.shadowColor = 'rgba(224, 170, 69, 0.9)';
    ctx.shadowBlur = 12 * u;
    drawConnections(ctx, p, POSE_CONNECTIONS, width, height, 'rgba(246, 201, 110, 0.92)', 3.2 * u);
    drawDots(ctx, p, POSE_DOTS, width, height, '#fff0c8', 4.2 * u);
  }

  // Hands: cyan for image-left hand, gold for image-right hand.
  const handColors = ['rgba(121, 232, 255, 0.95)', 'rgba(255, 206, 112, 0.98)'];
  const handDotColors = ['#d9f8ff', '#fff1cc'];
  input.hands.forEach((hand, index) => {
    if (!hand.landmarks || hand.landmarks.length !== 21) return;
    const color = handColors[index % handColors.length];
    const dot = handDotColors[index % handDotColors.length];
    ctx.globalAlpha = 0.98;
    ctx.shadowColor = color;
    ctx.shadowBlur = 14 * u;
    drawConnections(ctx, hand.landmarks, HAND_CONNECTIONS, width, height, color, 2.8 * u);
    drawDots(
      ctx,
      hand.landmarks,
      Array.from({ length: 21 }, (_, i) => i),
      width,
      height,
      dot,
      3.4 * u,
    );
  });

  ctx.restore();
}
