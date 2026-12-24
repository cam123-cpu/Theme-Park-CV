import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { readySnapshot } from "../fixtures/snapshots";
import { useVideoStream } from "./useVideoStream";

const snap = (run_id: string, video_stream_url: string | null = "/api/video/stream.mjpg") => ({
  ...readySnapshot,
  run_id,
  video_stream_url,
});

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

it("asks for the stream again when the app was restarted, even after an error", () => {
  const h = renderHook(({ s }) => useVideoStream(s), { initialProps: { s: snap("run-1") } });
  expect(h.result.current.url).toBe("/api/video/stream.mjpg?run=run-1");
  act(() => h.result.current.onError());
  expect(h.result.current.failed).toBe(true);
  h.rerender({ s: snap("run-2") });
  expect(h.result.current).toMatchObject({ url: "/api/video/stream.mjpg?run=run-2", failed: false });
});

it("tries a failed stream again by itself", () => {
  const h = renderHook(() => useVideoStream(snap("run-1"), true));
  expect(h.result.current.url).toBe("/api/video/stream.mjpg?run=run-1&annotate=0");
  act(() => h.result.current.onError());
  act(() => void vi.advanceTimersByTime(2900));
  expect(h.result.current.failed).toBe(true);
  act(() => void vi.advanceTimersByTime(200));
  expect(h.result.current.failed).toBe(false);
});

it("has no address without a video", () => {
  expect(renderHook(() => useVideoStream(snap("run-1", null))).result.current).toMatchObject({ url: null, failed: false });
});

it("lets go of the stream when the picture is removed, so old streams do not block the buttons", () => {
  const { ref } = renderHook(() => useVideoStream(snap("run-1"))).result.current;
  const img = document.createElement("img");
  img.src = "/api/video/stream.mjpg";
  const removed = ref(img);
  expect(img.hasAttribute("src")).toBe(true);
  removed();
  expect(img.hasAttribute("src")).toBe(false);
});
