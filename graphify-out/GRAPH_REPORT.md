# Graph Report - /home/lucas/BUDA-SW  (2026-07-15)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 714 nodes · 1171 edges · 38 communities (29 shown, 9 thin omitted)
- Extraction: 87% EXTRACTED · 13% INFERRED · 0% AMBIGUOUS · INFERRED: 149 edges (avg confidence: 0.68)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- app.py
- servidor.py
- OllamaClient
- Orquestrador
- classify_expression
- profiling.py
- executar_treinamento
- detector.py
- predict_fusion.py
- SLMClient
- __init__.py
- train_cnn.py
- predict_v2.py
- __init__.py
- Transcritor
- Sintetizador
- describe_scene
- IndiceRecuperacao
- perspective3d.py
- fuzz_falibilidade.py
- testar_interagir.sh
- relatorio_interacoes.py
- sondar_rag.sh
- cache_landmarks.py
- testar_api.sh
- client_example.py
- train_mlp.py
- testar_voz.sh
- __init__.py
- __init__.py
- __init__.py
- Event
- Exception
- UploadFile

## God Nodes (most connected - your core abstractions)
1. `classify_expression()` - 22 edges
2. `run()` - 20 edges
3. `_event_worker()` - 19 edges
4. `MemoriaInteracao` - 18 edges
5. `ClienteOllama` - 17 edges
6. `OllamaClient` - 16 edges
7. `AffectHeuristicTests` - 16 edges
8. `Orquestrador` - 16 edges
9. `executar_treinamento()` - 14 edges
10. `EmotionState` - 14 edges

## Surprising Connections (you probably didn't know these)
- `main()` --calls--> `EmotionDetector`  [INFERRED]
  attention-aware-toy/tests/test_emotions.py → attention-aware-toy/src/emotions/detector.py
- `describe_scene()` --indirect_call--> `OllamaError`  [INFERRED]
  attention-aware-toy/src/llm/scene_describer.py → attention-aware-toy/src/llm/ollama_client.py
- `generate_response()` --calls--> `profile_block()`  [INFERRED]
  attention-aware-toy/src/llm/response_generator.py → attention-aware-toy/src/profiling.py
- `run()` --calls--> `generate_response()`  [INFERRED]
  attention-aware-toy/src/text_app.py → attention-aware-toy/src/llm/response_generator.py
- `_load()` --calls--> `MudraFusionPredictor`  [INFERRED]
  Detector_Visual_de_mudras/api/app.py → Detector_Visual_de_mudras/api/predictor.py

## Import Cycles
- None detected.

## Communities (38 total, 9 thin omitted)

### Community 0 - "app.py"
Cohesion: 0.07
Nodes (45): _attention_worker(), AttentionPacket, _build_context(), _camera_worker(), draw_mudra_probe(), draw_status_hud(), EmotionSnapshot, _event_worker() (+37 more)

### Community 1 - "servidor.py"
Cohesion: 0.06
Nodes (49): Alternativa, ciclo_de_vida(), Contexto, EmocaoContexto, _fallback_template(), gerar(), GerarRequisicao, GerarResposta (+41 more)

### Community 2 - "OllamaClient"
Cohesion: 0.06
Nodes (37): Language model response components., _configured_clients(), ensure_ollama_ready(), Lifecycle helpers for the Ollama models owned by the application., Exit early unless Ollama and every configured model are available., Unload the application's models without hiding an earlier shutdown error., unload_models(), GestureDescriptionMock (+29 more)

### Community 3 - "Orquestrador"
Cohesion: 0.06
Nodes (42): ErroServico, Orquestrador, Any, Exception, Fala proativa do robô: envia o contexto de percepção (gatilho, emoção,         m, Etapa 3: envia o texto ao serviço TTS e retorna os bytes do WAV., Consulta /saude de cada serviço; retorna um mapa serviço -> disponível., Erro ao chamar um dos microsserviços do pipeline. (+34 more)

### Community 4 - "classify_expression"
Cohesion: 0.07
Nodes (21): _clamp01(), classify_expression(), EmotionDetector, NDArray, Apparent facial-expression detection with MediaPipe blendshapes., Detect apparent facial expression from one OpenCV BGR frame., Return apparent expression for a BGR frame, or None when no face exists., Release MediaPipe resources. (+13 more)

### Community 5 - "profiling.py"
Cohesion: 0.07
Nodes (37): _average(), _component_for_step(), _emit_availability_once(), get_performance_log_path(), InteractionMetrics, _NvidiaMonitor, profile_interaction(), profile_step() (+29 more)

### Community 6 - "executar_treinamento"
Cohesion: 0.07
Nodes (41): device, dtype, Namespace, PreTrainedModel, PreTrainedTokenizer, analisar_argumentos(), executar_treinamento(), preparar_dataset() (+33 more)

### Community 7 - "detector.py"
Cohesion: 0.10
Nodes (30): _attention_features(), AttentionComponents, AttentionDetector, AttentionFeatures, _clamp01(), _compose_score(), _distance(), _eye_symmetry_score() (+22 more)

### Community 8 - "predict_fusion.py"
Cohesion: 0.09
Nodes (28): BaseModel, Base64Image, _decode(), _load(), predict(), predict_base64(), FastAPI service for mudra classification using the landmark+CNN fusion.  Endpoin, _collect() (+20 more)

### Community 9 - "SLMClient"
Cohesion: 0.08
Nodes (17): main(), End-to-end integration test without the webcam.  Feeds a static image through th, play_wav_bytes(), Speaker playback of in-memory WAV bytes.  Uses sounddevice (PortAudio) + the std, Plays WAV bytes on the default (or named) output device., ndarray, Mic recording with a simple energy-based VAD.  record_utterance() waits for spee, Records one utterance from the mic; None if no speech in the window. (+9 more)

### Community 10 - "__init__.py"
Cohesion: 0.08
Nodes (17): Human attention detection components., AttentionSessionGate, AttentionState, GazeDurationTracker, Temporal filtering for attention scores., Map face presence and attention score to a discrete state., Measure uninterrupted time spent in the ATTENDING state., Return current continuous attentive-gaze duration in seconds. (+9 more)

### Community 11 - "train_cnn.py"
Cohesion: 0.09
Nodes (23): Dataset, CropDS, evaluate(), group_id(), load_index(), main(), make_model(), preload() (+15 more)

### Community 12 - "predict_v2.py"
Cohesion: 0.15
Nodes (24): build_feature(), group_id_from_name(), main(), normalize_hand(), Extract hand-landmark feature vectors from the Mudra dataset using MediaPipe.  F, landmarks: (21,3) array in image-normalized coords -> 66-value slot., Strip the _aug_* suffix so all variants of one photo share a group., Turn a HandLandmarker result into the fixed 132-value feature vector.      Retur (+16 more)

### Community 13 - "__init__.py"
Cohesion: 0.16
Nodes (19): AttentionResult, Attention estimate for one video frame., OpenCV debug visualizations., draw_attention_overlay(), draw_emotion_overlay(), NDArray, uint8, OpenCV drawing and debug-window helpers. (+11 more)

### Community 14 - "Transcritor"
Cohesion: 0.14
Nodes (17): ciclo_de_vida(), BaseModel, FastAPI, UploadFile, Confirma que o modelo de transcrição está carregado., Recebe um arquivo de áudio e devolve a transcrição em texto.      O áudio pode e, RespostaSaude, Segmento (+9 more)

### Community 15 - "Sintetizador"
Cohesion: 0.15
Nodes (13): ciclo_de_vida(), falar(), FalarRequisicao, BaseModel, FastAPI, Confirma que o pipeline de síntese está carregado., Recebe um texto e devolve um arquivo WAV (16-bit PCM, 24 kHz, mono).      A resp, RespostaSaude (+5 more)

### Community 16 - "describe_scene"
Cohesion: 0.19
Nodes (11): describe_scene(), _encode_frame(), NDArray, uint8, Describe webcam frames with a local Qwen vision-language model., Resize and encode a BGR frame as base64 JPEG for Ollama., Describe a captured BGR frame using Qwen VLM with a safe fallback., profile_block() (+3 more)

### Community 17 - "IndiceRecuperacao"
Cohesion: 0.25
Nodes (5): IndiceRecuperacao, Any, Índice de embeddings para busca semântica sobre pares Q&A.      Uso:         ind, Args:             pares: Lista de dicionários {"pergunta": ..., "resposta": ...}, Retorna os top_k pares mais semelhantes à consulta, ordenados por score.

### Community 18 - "perspective3d.py"
Cohesion: 0.29
Nodes (3): Quintuple the Mudra dataset (original + 4 variants) using 3D rotations.  For eve, Add horizontally-MIRRORED variants of the dataset, so the model generalizes acro, 3D-rotation perspective augmentation for the Mudra dataset.  Simulates viewing t

### Community 19 - "fuzz_falibilidade.py"
Cohesion: 0.60
Nodes (5): call(), falha(), main(), ok(), secao()

### Community 20 - "testar_interagir.sh"
Cohesion: 0.60
Nodes (5): falha(), interagir(), ok(), secao(), testar_interagir.sh script

### Community 21 - "relatorio_interacoes.py"
Cohesion: 0.60
Nodes (4): chamar_interagir(), main(), montar_contexto(), POST no /interagir; retorna (resposta_dict | None, latencia_s, erro).

### Community 22 - "sondar_rag.sh"
Cohesion: 0.40
Nodes (4): LIMIAR_LACUNA, LIMIAR_OK, sondar_rag.sh script, TOP_K

### Community 23 - "cache_landmarks.py"
Cohesion: 0.67
Nodes (3): group_id_from_name(), main(), Run MediaPipe HandLandmarker ONCE over the whole dataset and cache the RAW landm

### Community 24 - "testar_api.sh"
Cohesion: 0.83
Nodes (3): testar_api.sh script, testar(), verificar_servidor()

## Knowledge Gaps
- **4 isolated node(s):** `sondar_rag.sh script`, `TOP_K`, `LIMIAR_LACUNA`, `LIMIAR_OK`
  These have ≤1 connection - possible missing edges or undocumented components.
- **9 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `generate_response()` connect `classify_expression` to `describe_scene`, `OllamaClient`, `__init__.py`?**
  _High betweenness centrality (0.045) - this node is a cross-community bridge._
- **Why does `predict()` connect `predict_fusion.py` to `Orquestrador`?**
  _High betweenness centrality (0.042) - this node is a cross-community bridge._
- **Are the 15 inferred relationships involving `classify_expression()` (e.g. with `.test_brow_down_alone_maps_to_neutral_expression()` and `.test_coherent_negative_cues_map_to_negative_expression()`) actually correct?**
  _`classify_expression()` has 15 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `run()` (e.g. with `_attention_worker()` and `_camera_worker()`) actually correct?**
  _`run()` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `_event_worker()` (e.g. with `record_utterance()` and `run()`) actually correct?**
  _`_event_worker()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 10 inferred relationships involving `MemoriaInteracao` (e.g. with `Alternativa` and `Contexto`) actually correct?**
  _`MemoriaInteracao` has 10 INFERRED edges - model-reasoned connections that need verification._
- **Are the 11 inferred relationships involving `ClienteOllama` (e.g. with `Alternativa` and `ciclo_de_vida()`) actually correct?**
  _`ClienteOllama` has 11 INFERRED edges - model-reasoned connections that need verification._