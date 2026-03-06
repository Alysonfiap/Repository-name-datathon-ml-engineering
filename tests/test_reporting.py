import numpy as np
from pathlib import Path

from src.reporting import save_metrics_report

def test_save_metrics_report_gera_txt_e_json(tmp_path: Path):
    cm = np.array([[55, 402],
                   [3, 305]])

    save_metrics_report(
        tmp_path,
        model_name="HGB",
        best_params={"max_depth": 6, "learning_rate": 0.03},
        threshold=0.07,
        precision=0.4314,
        recall=0.9902,
        f1=0.6010,
        confusion_matrix=cm,
        n_test=765,
        positives_true=308,
        positives_pred=707,
        save_txt=True,
        save_json=True,
    )

    assert (tmp_path / "metrics_summary.json").exists()
    assert (tmp_path / "metrics_summary.txt").exists()

    txt = (tmp_path / "metrics_summary.txt").read_text(encoding="utf-8")
    assert "MODEL REPORT" in txt