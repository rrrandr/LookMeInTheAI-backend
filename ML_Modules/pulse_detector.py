import numpy as np
import time
import cv2
import mediapipe as mp


class findFaceGetPulse(object):
    def __init__(self):
        self.frame_in = np.zeros((10, 10))
        self.frame_out = np.zeros((10, 10))
        self.fps = 0
        self.buffer_size = 250
        self.times = []
        self.samples = []
        self.freqs = []
        self.fft = []
        self.t0 = time.time()
        self.bpm = 0
        self.face_rect = [1, 1, 2, 2]
        self.output_dim = 13
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(min_detection_confidence=0.5)


    def get_subface_coord(self, fh_x, fh_y, fh_w, fh_h):
        x, y, w, h = self.face_rect
        return [int(x + w * fh_x - (w * fh_w / 2.0)),
                int(y + h * fh_y - (h * fh_h / 2.0)),
                int(w * fh_w),
                int(h * fh_h)]

    def get_subface_means(self, coord):
        x, y, w, h = coord
        subframe = self.frame_in[y:y + h, x:x + w, :]
        v1 = np.mean(subframe[:, :, 0])
        v2 = np.mean(subframe[:, :, 1])
        v3 = np.mean(subframe[:, :, 2])
        return (v1 + v2 + v3) / 3.

    def pulse_rate_detect(self):
        self.frame_out = self.frame_in

        self.gray = cv2.equalizeHist(cv2.cvtColor(self.frame_in, cv2.COLOR_BGR2GRAY))

        # MediaPipe face detection
        results = self.face_detection.process(self.frame_in)
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = self.frame_in.shape
                y_offset = max(int(bboxC.ymin * ih) - 40, 0)
                y, h = y_offset, int(bboxC.height * ih) + 40
                x, w = int(bboxC.xmin * iw), int(bboxC.width * iw)
                self.face_rect = (x, y, w, h)

        if set(self.face_rect) != set([1, 1, 2, 2]):
            x, y, w, h = self.face_rect

            forehead1 = self.get_subface_coord(0.5, 0.18, 0.25, 0.15)

            vals = self.get_subface_means(forehead1)

            # Calculate processed data
            processed = vals
            current_time = time.time()
            self.samples.append(vals)
            self.times.append(current_time - self.t0)

            # Ensure data buffer size doesn't exceed the limit
            L = len(self.times)
            if L > self.buffer_size:
                self.times = self.times[-self.buffer_size:]
                self.samples = self.samples[-self.buffer_size:]

            if L > 10:
                # Convert self.samples to a NumPy array
                processed = np.array(self.samples)

                if len(processed) == 0:
                    # Handle the case where processed is empty
                    # print("Processed array is empty.")
                    return

                # Ensure even_times has the same length as self.times
                even_times = np.linspace(self.times[0], self.times[-1], L)

                # Interpolate processed data based on even_times
                try:
                    interpolated = np.interp(even_times, self.times, processed)
                except ValueError as e:
                    return

                # Update self.output_dim using the shape attribute
                self.output_dim = processed.shape[0]

                self.fps = float(L) / (self.times[-1] - self.times[0])
                interpolated = np.hamming(L) * interpolated
                interpolated = interpolated - np.mean(interpolated)
                raw = np.fft.rfft(interpolated)
                phase = np.angle(raw)
                self.fft = np.abs(raw)
                self.freqs = float(self.fps) / L * np.arange(L / 2 + 1)

                freqs = 60. * self.freqs
                idx = np.where((freqs > 50) & (freqs < 180))

                if idx[0].size == 0:
                    # print("No valid frequency indices found in the specified range.")
                    return

                # Check that idx is within the bounds of self.fft
                valid_idx = idx[0][idx[0] < len(self.fft)]
                if len(valid_idx) == 0:
                    # print("No valid indices after bounds check.")
                    return

                pruned = self.fft[valid_idx]
                phase = phase[valid_idx]

                pfreq = freqs[valid_idx]
                self.freqs = pfreq
                self.fft = pruned

                if len(pruned) == 0:
                    # print("Pruned array is empty.")
                    return

                idx2 = np.argmax(pruned)

                if idx2 >= len(phase):
                    return

                t = (np.sin(phase[idx2]) + 1.) / 2.
                t = 0.9 * t + 0.1
                alpha = t
                beta = 1 - t

                self.bpm = self.freqs[idx2]

                x, y, w, h = self.get_subface_coord(0.5, 0.18, 0.25, 0.15)
                subface_in = self.frame_in[y:y + h, x:x + w]
                subface_gray = self.gray[y:y + h, x:x + w]

                if subface_in.shape[:2] != subface_gray.shape:
                    # print("Shape mismatch between color and gray subface regions.")
                    return

                r = alpha * subface_in[:, :, 0]
                g = alpha * subface_in[:, :, 1] + beta * subface_gray
                b = alpha * subface_in[:, :, 2]
                self.frame_out[y:y + h, x:x + w] = cv2.merge([r, g, b])
