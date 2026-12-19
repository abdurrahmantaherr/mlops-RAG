# Dataset

Insurance policy wordings published by **UBL Insurers**
(candidate dataset from the assignment: <https://ublinsurers.com/media/policy-wordings>).

| File (in `data/raw/`) | Product | Pages | Text extraction | Chunks (256 tok / 10 %) |
|---|---|---:|---|---:|
| `Motor-Insurance-Policy-Wording.pdf` | Private car (motor) | 3 | scanned -> OCR (Tesseract) | 18 |
| `Home-Insurance-Policy-Wording.pdf` | Home / fire with endorsements | 14 | scanned -> OCR (Tesseract) | 34 |
| `Domestic-Air-Travel-Policy-Wording.pdf` | Domestic air travel | 19 | embedded text | 42 |
| `Policy-Wording-ScheduleEx.-Countries.pdf` | International travel (Schengen-excluded countries schedule) | 23 | embedded text | 60 |

Total: 4 documents, 59 pages, **154 chunks** in the `insurance_documents` Qdrant collection.

The four PDFs (~10 MB) are included in this repository for coursework use only. They remain the
property of UBL Insurers; the original source is the URL above. To index them, run:

```powershell
python scripts\ingest_all.py
```

Known data quality issues:
* The motor and home PDFs are scanned images, so their text comes from OCR and contains
  some recognition errors (e.g. "Ifthe", "vamishes").
* Pages 18-19 of the domestic air travel PDF are in Urdu using a font without a usable
  text layer; the extracted text is garbled and not useful for retrieval.

The evaluation questions and reference answers are in `evaluation/eval_dataset.json`.
