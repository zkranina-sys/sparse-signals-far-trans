> **This folder is the team's final defence submission** (method `gbm_qwen_asset_encoder`), AVITO cohort. Index: [`../FINAL_DEFENCE.md`](../FINAL_DEFENCE.md).

# FAR-Trans: финальный метод `gbm_qwen_asset_encoder` (AVITO)

Метод заморожен 04.12.2026 на dev-срезах 2021-03-01…2021-07-01. Официальный набор для выбора варианта не использовался.
Официальный прогон — один раз на 1 000 пользователях пакета `FAR_Trans_AVITO_Final_vF`.

## Метод
LightGBM lambdarank (300 деревьев, 63 листа, lr 0.06, seed 0, детерминированный), 59 признаков: 56 поведенческих
(доля в портфеле, свежесть, затухающая частота, продажи, совместные покупки, популярность, профиль клиента) и 3 признака
похожести по векторам описаний активов от `Qwen/Qwen3-4B-Instruct-2507` (ревизия `cdbee75f…`, fp16, среднее скрытых
состояний, 2 560 чисел; роль LLM — Encoder). LLM при выдаче не вызывается: невалидных ответов 0, fallback 0.

## Официальный результат AVITO (1 000 польз., 149 с покупками)
| Метод | nDCG@10, все | покупатели |
|---|---|---|
| **gbm_qwen_asset_encoder (сдаётся)** | **0.07153** | 0.4800 |
| контроль TF-IDF | 0.07278 | 0.4885 |
| без текста | 0.07110 | 0.4772 |
| Latest Buy | 0.06558 | 0.4401 |
| LLM Encoder курса (цель) | 0.06526 | 0.4380 |
| LLM Ranker курса (Qwen3-1.7B, 50 кандидатов CBF) | 0.03407 | 0.2287 |
| исходный порядок тех же кандидатов (контроль Ranker) | 0.03208 | 0.2153 |

Сдаваемый − Encoder курса: +0.0063 [+0.0021; +0.0107], p = 0.033 — требуемая цель выполнена.
Абляция: LLM-признаки значимой прибавки не дают, выигрыш — от бустинга на поведенческих признаках.
Сдаваемый − Ranker курса: +0.0375 [+0.0284; +0.0473], p < 0.001. Ranker посчитан скриптом курса на RTX 3080 Ti (bfloat16, 1 620 с);
278 из 1 000 ответов невалидны и заменены fallback скрипта (`outputs/avito/ranker_*.json`). Полные цифры и
парные сравнения: `outputs/avito/avito_report.json`. Статья: `report/Sparse_Signals_AVITO_Final_Report_EN.pdf`.

## Файлы
| Путь | Что это |
|---|---|
| `protocol.py`, `features.py`, `text.py`, `gbm.py`, `build_cache.py`, `rules.py` | данные, кандидаты, признаки, ранкер, правила Latest Buy |
| `run_official.py` | заморозка конфигурации (хэши кода, векторов, модели) |
| `run_avito.py` | официальный прогон на 1 000 пользователях AVITO |
| `tests/test_no_future.py` | признаки не меняются при удалении строк с датой ≥ среза |
| `llm/encode_assets.py` | LLM-энкодер описаний активов (Qwen) |
| `emb/` | тексты активов, векторы Qwen (`llm.npz`, 833 × 2560), манифест, счётчики TF-IDF |
| `outputs/predictions.csv` | файл для сдачи, 10 000 строк, sha256 e184e5d7356e936c5de81284c17213a5d48d34936e4e479db97139a58e95ec2f |
| `outputs/gbm_final_2021-09-01.txt` | финальная модель; `gbm_ctrl_*`, `gbm_none_*` — контроли (TF-IDF, без текста) |
| `outputs/final_config.json` | замороженная конфигурация |
| `outputs/avito/` | предсказания, контроли и метрики прогона AVITO |
| `outputs/avito/baseline_predictions.csv` | предсказания бейзлайнов курса на тех же 1 000 пользователях, 80 000 строк (8 методов × 10 000): `popularity`, `cbf`, `latest_buy`, `latest_buy_or_sell`, `latest_original_text_fill`, `latest_llm_encoder_fill` (LLM Encoder курса), `candidate_order_first10`, `llmrank` (LLM Ranker курса). Получены скриптами курса, не нашим кодом; оценка одного метода: `avito_final_evaluate.py --predictions outputs/avito/baseline_predictions.csv --method llmrank` |
| `report/` | командная статья AVITO (PDF), отдельное приложение `Sparse_Signals_AVITO_Appendix_EN.pdf` (59 входных полей, пример работы энкодера) и исходники HTML; сборка: `google-chrome --headless --no-pdf-header-footer --print-to-pdf=out.pdf Sparse_Signals_AVITO_Final_Report_EN.html` |
| `REPRODUCIBILITY.md`, `verify.py`, `requirements.txt` | что и как воспроизводится, проверка хэшей, версии пакетов |
| `llm/requirements-encoder.txt`, `emb/llm_environment.json` | окружение прогона энкодера Qwen |

## Запуск
Полная инструкция, окружение и пределы воспроизводимости: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).
Окружение официального прогона: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, lightgbm 4.7.0 (`requirements.txt`).
Рядом должны лежать `../Data FAR-Trans` (CSV FAR-Trans) и `../FAR_Trans_AVITO_Final` (распакованный пакет курса).
```bash
python3 verify.py               # хэши замороженных файлов и сдаваемого predictions.csv, данные не нужны
python3 run_avito.py final      # -> outputs/avito/predictions.csv и outputs/predictions.csv
python3 ../FAR_Trans_AVITO_Final/avito_final_evaluate.py --data-dir "../Data FAR-Trans" --predictions outputs/predictions.csv
python3 tests/test_no_future.py
```
Переобучение с нуля: `build_cache.py`, затем `gbm.py train --val 2021-09-01 --tag final --drop tfidf_prof,tfidf_rprof,tfidf_max`.
Векторы Qwen: `llm/encode_assets.py`, окружение в `llm/requirements-encoder.txt` и `emb/llm_environment.json`
(Apple M3 Pro, mps, float16, torch 2.11.0, transformers 4.57.6). Векторы закоммичены, пересчитывать их не нужно.

## Не входит в репозиторий
Данные FAR-Trans, кэш таблиц кандидатов, промежуточные модели dev-срезов, логи сессий с ИИ.
