// Browser landmark extraction with MediaPipe Holistic (same .task model as the Python side).
// Only the 73 points the model uses are kept, as 146 numbers (x, y), null where missing,
// in the order of data/layout.py: left hand 21, right hand 21, 9 pose points, 22 face points.
import { FilesetResolver, HolisticLandmarker, type NormalizedLandmark } from "@mediapipe/tasks-vision";

const POSE_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24];
const FACE_IDX = [61, 291, 0, 17, 13, 14, 78, 308, 70, 105, 107, 336, 334, 300, 33, 133, 159, 145,
  362, 263, 386, 374];
export const N_PTS = 146;

export type Frame = (number | null)[];

export async function createHolistic(): Promise<HolisticLandmarker> {
  const vision = await FilesetResolver.forVisionTasks("/wasm"); // served locally: works offline
  return HolisticLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: "/models/holistic_landmarker.task", delegate: "CPU" },
    runningMode: "VIDEO",
  });
}

function push(out: Frame, pts: NormalizedLandmark[] | undefined, idx: number[]) {
  for (const i of idx) {
    const p = pts?.[i];
    out.push(p ? p.x : null, p ? p.y : null);
  }
}

const range21 = Array.from({ length: 21 }, (_, i) => i);

export function extract(h: HolisticLandmarker, video: HTMLVideoElement, ts: number): Frame {
  const r = h.detectForVideo(video, ts);
  const out: Frame = [];
  push(out, r.leftHandLandmarks[0], range21);
  push(out, r.rightHandLandmarks[0], range21);
  push(out, r.poseLandmarks[0], POSE_IDX);
  push(out, r.faceLandmarks[0], FACE_IDX);
  return out;
}

export function hasHand(f: Frame): boolean {
  return f.slice(0, 84).some((v) => v !== null);
}
