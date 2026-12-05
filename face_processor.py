import cv2
import dlib
import numpy as np
import logging

class FaceProcessor:
    """Handles face detection, landmark extraction, and refined ROI drawing for forehead and cheeks."""
    def __init__(self, predictor_path):
        self.face_detector = dlib.get_frontal_face_detector()
        try:
            self.landmark_predictor = dlib.shape_predictor(predictor_path)
            logging.info("Shape predictor loaded successfully.")
        except Exception as e:
            logging.error(f"Error loading shape predictor: {e}")
            raise e

    def draw_refined_rois(self, image, pts, draw_subregions=True):
        """
        Draws refined ROI rectangles (forehead, left cheek, right cheek) onto the image.
        If draw_subregions is True, each ROI is subdivided.
        """
        # --- Forehead ---
        forehead_top_y = np.min(pts[68:81, 1])
        forehead_bottom_y = int(np.mean(pts[19:27, 1]))
        x_min_face = np.min(pts[:, 0])
        x_max_face = np.max(pts[:, 0])
        face_width = x_max_face - x_min_face
        SHRINK_FACTOR_FOREHEAD = 0.4
        desired_width_f = face_width * SHRINK_FACTOR_FOREHEAD
        center_x_f = (x_min_face + x_max_face) // 2
        forehead_left_x = int(center_x_f - desired_width_f / 2)
        forehead_right_x = int(center_x_f + desired_width_f / 2)
        cv2.rectangle(
            image,
            (forehead_left_x, forehead_top_y),
            (forehead_right_x, forehead_bottom_y),
            (0, 255, 0), 2
        )
        if draw_subregions:
            fore_width = forehead_right_x - forehead_left_x
            fore_height = forehead_bottom_y - forehead_top_y
            cell_w = fore_width // 3
            cell_h = fore_height // 2
            for i in range(2):
                for j in range(3):
                    sub_left = forehead_left_x + j * cell_w
                    sub_top = forehead_top_y + i * cell_h
                    sub_right = (forehead_left_x + (j+1)*cell_w
                                 if j < 2 else forehead_right_x)
                    sub_bottom = (forehead_top_y + (i+1)*cell_h
                                  if i < 1 else forehead_bottom_y)
                    cv2.rectangle(
                        image,
                        (sub_left, sub_top),
                        (sub_right, sub_bottom),
                        (0, 128, 0), 1
                    )

        # --- Left Cheek ---
        left_cheek_top_y = np.max(pts[36:42, 1])
        left_cheek_bottom_y = int(np.mean(pts[48:55, 1]))
        left_cheek_left_x = pts[1, 0]
        left_cheek_right_x = pts[31, 0]
        SHRINK_FACTOR_CHEEK = 0.7
        l_width = left_cheek_right_x - left_cheek_left_x
        l_height = left_cheek_bottom_y - left_cheek_top_y
        l_center_x = (left_cheek_left_x + left_cheek_right_x) // 2
        l_center_y = (left_cheek_top_y + left_cheek_bottom_y) // 2
        new_l_width = int(l_width * SHRINK_FACTOR_CHEEK)
        new_l_height = int(l_height * SHRINK_FACTOR_CHEEK)
        left_cheek_left_x_new = l_center_x - new_l_width // 2
        left_cheek_right_x_new = l_center_x + new_l_width // 2
        left_cheek_top_y_new = l_center_y - new_l_height // 2
        left_cheek_bottom_y_new = l_center_y + new_l_height // 2
        cv2.rectangle(
            image,
            (left_cheek_left_x_new, left_cheek_top_y_new),
            (left_cheek_right_x_new, left_cheek_bottom_y_new),
            (255, 0, 0), 2
        )
        if draw_subregions:
            cheek_width = left_cheek_right_x_new - left_cheek_left_x_new
            cheek_height = left_cheek_bottom_y_new - left_cheek_top_y_new
            cell_w = cheek_width // 2
            cell_h = cheek_height // 2
            for i in range(2):
                for j in range(2):
                    sub_left = left_cheek_left_x_new + j * cell_w
                    sub_top = left_cheek_top_y_new + i * cell_h
                    sub_right = (left_cheek_left_x_new + (j+1)*cell_w
                                 if j < 1 else left_cheek_right_x_new)
                    sub_bottom = (left_cheek_top_y_new + (i+1)*cell_h
                                  if i < 1 else left_cheek_bottom_y_new)
                    cv2.rectangle(
                        image,
                        (sub_left, sub_top),
                        (sub_right, sub_bottom),
                        (128, 0, 0), 1
                    )

        # --- Right Cheek ---
        right_cheek_top_y = np.max(pts[42:48, 1])
        right_cheek_bottom_y = int(np.mean(pts[48:55, 1]))
        right_cheek_left_x = pts[35, 0]
        right_cheek_right_x = pts[15, 0]
        SHRINK_FACTOR_CHEEK = 0.7
        r_width = right_cheek_right_x - right_cheek_left_x
        r_height = right_cheek_bottom_y - right_cheek_top_y
        r_center_x = (right_cheek_left_x + right_cheek_right_x) // 2
        r_center_y = (right_cheek_top_y + right_cheek_bottom_y) // 2
        new_r_width = int(r_width * SHRINK_FACTOR_CHEEK)
        new_r_height = int(r_height * SHRINK_FACTOR_CHEEK)
        right_cheek_left_x_new = r_center_x - new_r_width // 2
        right_cheek_right_x_new = r_center_x + new_r_width // 2
        right_cheek_top_y_new = r_center_y - new_r_height // 2
        right_cheek_bottom_y_new = r_center_y + new_r_height // 2
        cv2.rectangle(
            image,
            (right_cheek_left_x_new, right_cheek_top_y_new),
            (right_cheek_right_x_new, right_cheek_bottom_y_new),
            (0, 0, 255), 2
        )
        if draw_subregions:
            cheek_width = right_cheek_right_x_new - right_cheek_left_x_new
            cheek_height = right_cheek_bottom_y_new - right_cheek_top_y_new
            cell_w = cheek_width // 2
            cell_h = cheek_height // 2
            for i in range(2):
                for j in range(2):
                    sub_left = right_cheek_left_x_new + j * cell_w
                    sub_top = right_cheek_top_y_new + i * cell_h
                    sub_right = (right_cheek_left_x_new + (j+1)*cell_w
                                 if j < 1 else right_cheek_right_x_new)
                    sub_bottom = (right_cheek_top_y_new + (i+1)*cell_h
                                  if i < 1 else right_cheek_bottom_y_new)
                    cv2.rectangle(
                        image,
                        (sub_left, sub_top),
                        (sub_right, sub_bottom),
                        (0, 0, 128), 1
                    )

        return image

    def get_all_face_landmarks(self, image, display=True, draw_subregions=True):
        """
        Detects all faces in the image and returns their refined landmarks.
        If display is True, draws the ROIs and overlays labels ("Face-0", "Face-1", etc.) on the image.
        Returns: (image_with_detections, list_of_landmark_arrays).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = sorted(self.face_detector(gray, 1), key=lambda rect: rect.left())
        if not faces:
            logging.warning("No faces detected.")
            return image, []

        landmarks_list = []
        image_with_detections = image.copy() if display else image

        for i, rect in enumerate(faces):
            shape = self.landmark_predictor(gray, rect)
            pts = np.array([[p.x, p.y] for p in shape.parts()])
            landmarks_list.append(pts)

            if display:
                image_with_detections = self.draw_refined_rois(
                    image_with_detections, pts, draw_subregions
                )
                x_min = int(np.min(pts[:, 0]))
                y_min = int(np.min(pts[:, 1]))
                label_text = f"Face-{i}"
                cv2.putText(
                    image_with_detections, label_text,
                    (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
                )

        return image_with_detections, landmarks_list

    def extract_forehead_roi_from_landmarks(self, frame, pts):
        """Returns the forehead ROI image."""
        top_y = np.min(pts[68:81, 1])
        bottom_y = int(np.mean(pts[19:27, 1]))
        x_min, x_max = np.min(pts[:, 0]), np.max(pts[:, 0])
        width = x_max - x_min
        SHRINK = 0.4
        desired = width * SHRINK
        center_x = (x_min + x_max) // 2
        left = int(center_x - desired / 2)
        right = int(center_x + desired / 2)
        h, w, _ = frame.shape
        left = max(0, left); right = min(w, right)
        top_y = max(0, top_y); bottom_y = min(h, bottom_y)
        return frame[top_y:bottom_y, left:right]

    def extract_left_cheek_roi_from_landmarks(self, frame, pts):
        """Returns the left cheek ROI image."""
        top_y = np.max(pts[36:42, 1])
        bottom_y = int(np.mean(pts[48:55, 1]))
        left, right = pts[1, 0], pts[31, 0]
        SHRINK = 0.7
        width, height = right - left, bottom_y - top_y
        cx, cy = (left + right)//2, (top_y + bottom_y)//2
        nw, nh = int(width*SHRINK), int(height*SHRINK)
        left_n, right_n = cx - nw//2, cx + nw//2
        top_n, bottom_n = cy - nh//2, cy + nh//2
        h, w, _ = frame.shape
        left_n = max(0, left_n); right_n = min(w, right_n)
        top_n = max(0, top_n); bottom_n = min(h, bottom_n)
        return frame[top_n:bottom_n, left_n:right_n]

    def extract_right_cheek_roi_from_landmarks(self, frame, pts):
        """Returns the right cheek ROI image."""
        top_y = np.max(pts[42:48, 1])
        bottom_y = int(np.mean(pts[48:55, 1]))
        left, right = pts[35, 0], pts[15, 0]
        SHRINK = 0.7
        width, height = right - left, bottom_y - top_y
        cx, cy = (left + right)//2, (top_y + bottom_y)//2
        nw, nh = int(width*SHRINK), int(height*SHRINK)
        left_n, right_n = cx - nw//2, cx + nw//2
        top_n, bottom_n = cy - nh//2, cy + nh//2
        h, w, _ = frame.shape
        left_n = max(0, left_n); right_n = min(w, right_n)
        top_n = max(0, top_n); bottom_n = min(h, bottom_n)
        return frame[top_n:bottom_n, left_n:right_n]

    def split_roi(self, roi, num_rows, num_cols):
        """Splits any given ROI into a grid of sub-ROIs."""
        if roi is None:
            return None
        h, w = roi.shape[:2]
        cell_h, cell_w = h//num_rows, w//num_cols
        sub_rois = []
        for i in range(num_rows):
            for j in range(num_cols):
                y0 = i*cell_h; x0 = j*cell_w
                y1 = h if i==num_rows-1 else (i+1)*cell_h
                x1 = w if j==num_cols-1 else (j+1)*cell_w
                sub_rois.append(roi[y0:y1, x0:x1])
        return sub_rois

    def split_forehead_into_small_rois_from_landmarks(self, frame, pts):
        roi = self.extract_forehead_roi_from_landmarks(frame, pts)
        return self.split_roi(roi, 2, 3)

    def split_left_cheek_into_small_rois_from_landmarks(self, frame, pts):
        roi = self.extract_left_cheek_roi_from_landmarks(frame, pts)
        return self.split_roi(roi, 2, 2)

    def split_right_cheek_into_small_rois_from_landmarks(self, frame, pts):
        roi = self.extract_right_cheek_roi_from_landmarks(frame, pts)
        return self.split_roi(roi, 2, 2)
