import json
import threading
import cv2
from ultralytics import YOLO

class VideoStream:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        self.thread = threading.Thread(target=self._update, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                break
            ret, frame = self.cap.read()
            if ret:
                self.ret, self.frame = ret, frame

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()


MANDATORY_EPIS = {"helmet", "gloves", "goggles", "mask"}

LABELS_PT = {
    "helmet": "Capacete",
    "gloves": "Luvas",
    "goggles": "Óculos",
    "mask": "Máscara"
}

CANONICAL_NAMES = {
    "respirator": "mask",
    "respirator_mask": "mask"
}

CONF_THRESHOLDS = {
    "helmet": 0.40,
    "gloves": 0.30,
    "goggles": 0.30,
    "mask": 0.35
}


def get_camera_source(config):
    source = config.get("camera_source", 0)

    # Aceita "phone", 1 ou use_phone_camera=true para a câmera do celular
    if source in (1, "1", "phone", "celular") or config.get("use_phone_camera"):
        url = config.get("phone_cam_url", "")
        if not url:
            raise ValueError(
                "phone_cam_url não configurado no config.json. "
                "Informe o endereço da câmera do celular ou use a webcam."
            )
        print(f"[INFO] Selecionado: Câmera do Celular ({url})")
        return url

    # Se for 0 (ou qualquer outro valor), usa o índice de webcam local
    index = config.get("webcam_index", 0)
    print(f"[INFO] Selecionado: Webcam Local (Índice {index})")
    return index


def run():
    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    default_conf = config.get("confidence_threshold", 0.80)
    model = YOLO(config.get("model_path", "best.pt"))

    cam_source = get_camera_source(config)

    stream = VideoStream(cam_source).start()

    try:
        while True:
            ret, frame = stream.read()
            if not ret or frame is None:
                continue

            # Usa o menor limite entre os EPIs para o modelo não descartar
            # detecções antes do filtro por EPI (CONF_THRESHOLDS)
            model_conf = min([default_conf, *CONF_THRESHOLDS.values()])
            results = model(frame, imgsz=1280, conf=model_conf, verbose=False)[0]
            detected_epis = set()

            if results.boxes:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    raw_label = model.names[cls_id].lower()
                    conf = float(box.conf[0])

                    epi_name = CANONICAL_NAMES.get(raw_label, raw_label)

                    if epi_name in MANDATORY_EPIS:
                        min_conf = CONF_THRESHOLDS.get(epi_name, default_conf)
                        if conf >= min_conf:
                            detected_epis.add(epi_name)
                            x1, y1, x2, y2 = map(int, box.xyxy[0])

                            label_str = f"{LABELS_PT.get(epi_name, epi_name)} {conf:.2f}"
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(
                                frame, label_str, (x1, max(y1 - 8, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                            )

            missing_epis = MANDATORY_EPIS - detected_epis

            cv2.rectangle(frame, (5, 5), (600, 45), (0, 0, 0), -1)

            if missing_epis:
                text = "FALTANDO: " + ", ".join(LABELS_PT.get(e, e) for e in missing_epis)
                color = (0, 0, 255)
            else:
                text = "STATUS: Todos os EPIs Detectados!"
                color = (0, 255, 0)

            cv2.putText(frame, text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("Monitoramento de EPIs", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
