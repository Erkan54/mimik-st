"""Runtime parity, latency and the real reference-analysis UI subprocess."""
import json
import os
import time
from pathlib import Path
import numpy as np
from basic_v2_common import read_csv, save_json, sha

ROOT=Path(__file__).resolve().parent


def main():
    from studio_runtime import GithubBlendRuntime
    config=json.loads((ROOT/"models/github/runtime.json").read_text(encoding="utf-8"))
    model=GithubBlendRuntime()
    images=np.load(ROOT/"data/pixel_v3/processed/images.npy",mmap_mode="r")
    with np.load(ROOT/"reports/github_integrations/validation_predictions.npz",allow_pickle=False) as saved:
        indices=saved["indices"][:12].copy()
        expected=config["local_weight"]*saved["local_v3"][:12]+(1-config["local_weight"])*saved[config["external_model"]][:12]
    actual=[]
    for index in indices:
        rgb=np.repeat(images[index,0,...,None],3,axis=2)
        actual.append(model.predict(rgb,(0.,0.,1.,1.)))
    actual=np.asarray(actual)
    np.testing.assert_allclose(actual,expected,atol=3e-4,rtol=1e-3)
    np.testing.assert_allclose(actual.sum(axis=1),1.,atol=1e-5)
    timings=[]
    for _ in range(40):
        started=time.perf_counter()
        model.predict(rgb,(0.,0.,1.,1.))
        timings.append((time.perf_counter()-started)*1000)
    report={"runtime_parity_passed":True,"validation_samples":len(indices),"maximum_probability_difference":float(np.abs(actual-expected).max()),
            "model_label":model.label,"provider":model.external.provider,"median_model_ms":round(float(np.median(timings)),2),
            "p95_model_ms":round(float(np.percentile(timings,95)),2),"latency_scope":"One cropped face including both CNNs, external ONNX, preprocessing and output transfer; excludes camera, tracking, UI.",
            "selection_sha256":sha(ROOT/"models/github/selection.json")}
    del model
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication,QFileDialog
    from mimik_studio import StudioWindow,STYLE
    app=QApplication([])
    app.setStyleSheet(STYLE)
    window=StudioWindow(preview=True)
    row=next(r for r in read_csv(ROOT/"data/basic_v2/features/accepted_samples.csv") if r["sample_id"]=="faces:test:13")
    original=QFileDialog.getOpenFileName
    QFileDialog.getOpenFileName=lambda *args,**kwargs:(str(ROOT/row["image_path"]),"")
    window.analyze_reference_photo()
    QFileDialog.getOpenFileName=original
    def finished(code,status):
        report["au_ui_subprocess_exit_code"]=code
        report["au_ui_rows"]=window.au_table.rowCount()
        report["au_ui_passed"]=code==0 and window.au_table.rowCount()==20
        report["comparison_ui_rows"]=window.comparison_table.rowCount()
        report["model_choices"]=window.model_mode.count()
        QTimer.singleShot(0,app.quit)
    window.aux_process.finished.connect(finished)
    QTimer.singleShot(60000,app.quit)
    app.exec()
    window.close()
    assert report.get("au_ui_passed"),report
    save_json(ROOT/"reports/github_integrations/studio_integration_verification.json",report)
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=="__main__":main()
