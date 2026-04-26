from __future__ import annotations

import csv
import pathlib
import time
from dataclasses import asdict

import cv2

from .coach import Coach
from .config import RuntimeConfig, SignalThresholds
from .face_analysis import FaceAnalyzer
from .features import TemporalFeatureBuffer
from .ml_model import MLStateModel
from .notifier import ChangeNotifier
from .state_engine import StateEngine, StateSmoother
from .types import StatePrediction, WindowFeatures


def run(
    runtime: RuntimeConfig,
    thresholds: SignalThresholds,
    no_ui: bool,
    log_csv: str | None,
    append_log: bool = False,
) -> int:
    window_name = "Emotions To Work - Prototype"
    cap = cv2.VideoCapture(runtime.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, runtime.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, runtime.height)

    if not cap.isOpened():
        print("Erro: nao foi possivel abrir a webcam.")
        return 2

    analyzer = FaceAnalyzer(thresholds)
    features = TemporalFeatureBuffer(runtime.window_seconds, thresholds)
    engine = StateEngine(runtime, thresholds)
    smoother = StateSmoother()
    coach = Coach()
    notifier = ChangeNotifier(enabled=runtime.beep_on_change)
    ml_model = None

    if runtime.use_ml:
        if not runtime.model_path:
            print("Aviso: --ml foi informado sem --model-path. Mantendo inferencia heuristica.")
        else:
            try:
                ml_model = MLStateModel.load(runtime.model_path)
                print(f"Modelo supervisionado carregado: {runtime.model_path} (v{ml_model.version})")
            except Exception as exc:
                print(f"Aviso: falha ao carregar modelo '{runtime.model_path}': {exc}")
                print("Continuando com inferencia heuristica.")

    if not no_ui:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if runtime.ui_width and runtime.ui_height:
            cv2.resizeWindow(window_name, runtime.ui_width, runtime.ui_height)

    writer = None
    csv_file = None
    if log_csv:
        log_path = pathlib.Path(log_csv)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = log_path.exists()
        has_content = file_exists and log_path.stat().st_size > 0
        mode = "a" if append_log else "w"
        csv_file = log_path.open(mode, newline="", encoding="utf-8")
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "ts",
                "samples",
                "face_presence_ratio",
                "closed_ratio",
                "blinks_per_min",
                "yawns_per_min",
                "gaze_away_ratio",
                "head_motion",
                "pred_state",
                "pred_confidence",
                "pred_reason",
                "pred_source",
                "stable_state",
                "user_label",
            ],
        )
        if not append_log or not has_content:
            writer.writeheader()

    last_infer = 0.0
    pred_state = "neutro"
    pred_conf = 0.0
    pred_reason = "inicializando"
    pred_source = "heuristico"
    stable_state = "neutro"
    active_label = ""
    tip_title = "Estado neutro"
    tip_message = "Ajuste postura e defina o proximo checkpoint."

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Aviso: frame invalido da webcam.")
                break

            ts = time.time()
            signal = analyzer.process(frame, ts=ts)
            features.update(signal)

            if ts - last_infer >= runtime.infer_interval_seconds:
                window = features.build()
                prediction, pred_source = _predict_state(
                    window,
                    engine=engine,
                    ml_model=ml_model,
                    ml_min_confidence=runtime.ml_min_confidence,
                )
                updated_state = smoother.update(prediction)
                if updated_state != stable_state:
                    notifier.notify_change()
                stable_state = updated_state
                tip = coach.tip_for(stable_state)

                pred_state = prediction.state
                pred_conf = prediction.confidence
                pred_reason = prediction.reason
                tip_title = tip.title
                tip_message = tip.message

                if writer:
                    row = asdict(window)
                    row["pred_state"] = prediction.state
                    row["pred_confidence"] = round(prediction.confidence, 3)
                    row["pred_reason"] = prediction.reason
                    row["pred_source"] = pred_source
                    row["stable_state"] = stable_state
                    row["user_label"] = active_label
                    writer.writerow(row)

                if no_ui:
                    print(
                        f"[{time.strftime('%H:%M:%S')}] state={stable_state} pred={pred_state} "
                        f"conf={pred_conf:.2f} source={pred_source} reason={pred_reason}"
                    )

                last_infer = ts

            if no_ui:
                continue

            _draw_overlay(
                frame,
                pred_state=pred_state,
                pred_conf=pred_conf,
                stable_state=stable_state,
                reason=pred_reason,
                source=pred_source,
                active_label=active_label,
                tip_title=tip_title,
                tip_message=tip_message,
            )
            if runtime.ui_width and runtime.ui_height:
                display = cv2.resize(frame, (runtime.ui_width, runtime.ui_height), interpolation=cv2.INTER_AREA)
            else:
                display = frame
            cv2.imshow(window_name, display)
            key = cv2.waitKeyEx(1)
            if _is_quit_key(key):
                break
            next_label = _label_from_key(key, active_label)
            if next_label != active_label:
                active_label = next_label
                text = active_label if active_label else "nenhum"
                print(f"[{time.strftime('%H:%M:%S')}] rotulo_manual={text}")
                notifier.notify_change()
    finally:
        if csv_file:
            csv_file.close()
        analyzer.close()
        cap.release()
        if not no_ui:
            cv2.destroyAllWindows()

    return 0


def _draw_overlay(
    frame,
    pred_state: str,
    pred_conf: float,
    stable_state: str,
    reason: str,
    source: str,
    active_label: str,
    tip_title: str,
    tip_message: str,
) -> None:
    label_text = active_label if active_label else "nenhum"
    lines = [
        f"Estado (pred): {pred_state} ({pred_conf:.2f})",
        f"Estado (estavel): {stable_state}",
        f"Fonte: {source}",
        f"Motivo: {reason}",
        f"Rotulo manual: {label_text} (1-5, 0 limpa)",
        f"Dica: {tip_title} - {tip_message}",
        "Tecla q para sair",
    ]

    color = (30, 220, 30)
    if stable_state in {"frustrado", "sobrecarregado"}:
        color = (0, 165, 255)
    elif stable_state == "cansado":
        color = (0, 0, 255)

    x, y = 16, 28
    cv2.rectangle(frame, (10, 8), (frame.shape[1] - 10, 190), (0, 0, 0), -1)
    alpha = 0.45
    overlay = frame.copy()
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x, y + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color if i < 2 else (240, 240, 240),
            1,
            cv2.LINE_AA,
        )


def _predict_state(
    window: WindowFeatures,
    engine: StateEngine,
    ml_model: MLStateModel | None,
    ml_min_confidence: float,
) -> tuple[StatePrediction, str]:
    if ml_model is None:
        return engine.predict(window), "heuristico"

    ml_pred = ml_model.predict(window)
    if ml_pred.confidence >= ml_min_confidence:
        return ml_pred, "ml"

    return engine.predict(window), "heuristico_fallback"


def _label_from_key(key: int, current_label: str) -> str:
    low = key & 0xFF
    mapping = {
        ord("1"): "focado",
        ord("2"): "frustrado",
        ord("3"): "cansado",
        ord("4"): "sobrecarregado",
        ord("5"): "neutro",
        ord("0"): "",
        97: "focado",   # numpad 1 (alguns ambientes)
        98: "frustrado",  # numpad 2
        99: "cansado",  # numpad 3
        100: "sobrecarregado",  # numpad 4
        101: "neutro",  # numpad 5
        96: "",  # numpad 0
        65457: "focado",  # keypad 1 (X11)
        65458: "frustrado",
        65459: "cansado",
        65460: "sobrecarregado",
        65461: "neutro",
        65456: "",
    }
    return mapping.get(key, mapping.get(low, current_label))


def _is_quit_key(key: int) -> bool:
    low = key & 0xFF
    return key == ord("q") or key == ord("Q") or low == ord("q") or low == ord("Q")
