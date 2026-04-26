# Emotions To Work - Prototipo em Python (Video)

Prototipo local para inferir estado de trabalho em tempo real usando webcam, sem audio.

Estados atuais do MVP:
- `focado`
- `frustrado`
- `cansado`
- `sobrecarregado`
- `neutro`

## Avisos
- Este projeto **nao** faz diagnostico medico ou psicologico.
- As inferencias sao heuristicas e podem errar.
- Todo processamento e local.

## Requisitos
- Python 3.10+
- Webcam funcional
- Linux: bibliotecas de sistema para OpenCV (`libgl1`, `libglib2.0-0`)

## Instalacao
```bash
sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Alternativa:
```bash
pip install -r requirements.txt
```

## Troubleshooting
- Erro `AttributeError: module 'mediapipe' has no attribute 'solutions'`:
```bash
source .venv/bin/activate
pip uninstall -y mediapipe
pip install mediapipe==0.10.14
pip install -e .
```

## Execucao
```bash
etw-prototype
```

Opcoes uteis:
```bash
etw-prototype --camera-index 0 --window-seconds 30 --infer-interval 0.5
etw-prototype --ui-width 1024 --ui-height 640
etw-prototype --log-csv logs/session.csv
etw-prototype --log-csv logs/session.csv --append-log
etw-prototype --no-ui
etw-prototype --no-beep
etw-prototype --ml --model-path models/state_model.joblib
```

Teclas durante execucao:
- `q`: sair

Comportamento de alerta:
- Um bip e emitido quando o estado estavel muda (`focado`, `frustrado`, `cansado`, `sobrecarregado`, `neutro`).
- Para desativar, use `--no-beep`.

## Coleta de rotulos para treino
Para treinar um modelo supervisionado, rode com log CSV e marque o estado percebido no teclado:

```bash
etw-prototype --log-csv logs/sessao_01.csv
```

Para continuar gravando no mesmo arquivo sem sobrescrever:
```bash
etw-prototype --log-csv logs/sessao_01.csv --append-log
```

Atalhos de rotulo manual (na janela do video):
- `1`: `focado`
- `2`: `frustrado`
- `3`: `cansado`
- `4`: `sobrecarregado`
- `5`: `neutro`
- `0`: limpar rotulo
- Numpad (`1..5` e `0`) tambem e aceito.

Os rotulos sao gravados na coluna `user_label` do CSV.
Quando um rotulo for reconhecido, o terminal imprime `rotulo_manual=...` para confirmacao.

## Treinamento do modelo
Com um ou mais CSVs rotulados:

```bash
etw-train-model --input logs/sessao_01.csv logs/sessao_02.csv --output models/state_model.joblib
```

## Execucao com modelo treinado
```bash
etw-prototype --ml --model-path models/state_model.joblib
```

Opcional de robustez:
```bash
etw-prototype --ml --model-path models/state_model.joblib --ml-min-confidence 0.55
```

## Gerar executaveis (Linux e Windows)
Importante:
- Binario Linux deve ser gerado em Linux.
- Binario Windows (`.exe`) deve ser gerado em Windows.
- Nao ha cross-build confiavel direto entre esses sistemas para este projeto.

Build local Linux:
```bash
bash scripts/build_linux.sh
```

Se aparecer erro de `ensurepip`/`venv` no Linux:
```bash
sudo apt-get update
sudo apt-get install -y python3-venv
# ou versao especifica, exemplo:
sudo apt-get install -y python3.12-venv
```

Build local Windows (PowerShell):
```powershell
powershell -ExecutionPolicy Bypass -File .\\scripts\\build_windows.ps1
```

Saida esperada:
- Linux: `dist/etw-prototype`
- Windows: `dist/etw-prototype.exe`

Build automatico dos dois via GitHub Actions:
- Workflow: `.github/workflows/build-executables.yml`
- Rode manualmente em `Actions > Build Executables > Run workflow`.
- Baixe os artefatos `etw-prototype-linux` e `etw-prototype-windows`.

## Estrutura
- `src/emotions_to_work/face_analysis.py`: landmarks e sinais faciais
- `src/emotions_to_work/features.py`: agregacao temporal de sinais
- `src/emotions_to_work/state_engine.py`: inferencia de estado
- `src/emotions_to_work/coach.py`: dicas por estado
- `src/emotions_to_work/app.py`: loop principal de video e overlay

## Proximos passos recomendados
- Calibracao por usuario (2-3 minutos iniciais)
- Ajuste de thresholds por ambiente de iluminacao
- Coleta de feedback explicito do usuario sobre utilidade das dicas
- Migrar heuristicas para classificador supervisionado
