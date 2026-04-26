from __future__ import annotations

import argparse

from .config import RuntimeConfig, SignalThresholds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etw-prototype",
        description="Prototipo de inferencia de estado por video (sem audio).",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Indice da webcam.")
    parser.add_argument("--width", type=int, default=1280, help="Largura de captura.")
    parser.add_argument("--height", type=int, default=720, help="Altura de captura.")
    parser.add_argument("--ui-width", type=int, default=None, help="Largura da janela de exibicao.")
    parser.add_argument("--ui-height", type=int, default=None, help="Altura da janela de exibicao.")
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=30.0,
        help="Janela temporal para agregacao de sinais.",
    )
    parser.add_argument(
        "--infer-interval",
        type=float,
        default=0.5,
        help="Intervalo entre inferencias de estado (segundos).",
    )
    parser.add_argument(
        "--min-face-presence",
        type=float,
        default=0.40,
        help="Presenca facial minima na janela para inferencia confiavel.",
    )
    parser.add_argument("--ml", action="store_true", help="Ativa inferencia por modelo supervisionado.")
    parser.add_argument("--model-path", type=str, default=None, help="Caminho do modelo .joblib.")
    parser.add_argument(
        "--ml-min-confidence",
        type=float,
        default=0.45,
        help="Confianca minima para aceitar predicao do modelo (senao usa heuristica).",
    )
    parser.add_argument("--no-ui", action="store_true", help="Executa sem janela de video.")
    parser.add_argument("--no-beep", action="store_true", help="Desativa bip de mudanca de estado.")
    parser.add_argument("--log-csv", type=str, default=None, help="Caminho para gravar logs CSV.")
    parser.add_argument(
        "--append-log",
        action="store_true",
        help="Anexa no CSV informado em --log-csv sem sobrescrever.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    runtime = RuntimeConfig(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        ui_width=args.ui_width,
        ui_height=args.ui_height,
        window_seconds=args.window_seconds,
        infer_interval_seconds=args.infer_interval,
        min_face_presence=args.min_face_presence,
        beep_on_change=not args.no_beep,
        model_path=args.model_path,
        use_ml=args.ml,
        ml_min_confidence=args.ml_min_confidence,
    )
    thresholds = SignalThresholds()

    from .app import run

    return run(
        runtime,
        thresholds,
        no_ui=args.no_ui,
        log_csv=args.log_csv,
        append_log=args.append_log,
    )


if __name__ == "__main__":
    raise SystemExit(main())
