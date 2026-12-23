"""Export labeled confusion matrices, F1 table and a concise two-page report."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.utils import ImageReader

def render(m):
    out = Path("results")
    labels = m["labels"]
    model_names = ["svm", "mobilenet"]
    matrices = [np.asarray(m[key]["confusion"]) for key in model_names]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
    vmax = max(int(x.max()) for x in matrices)
    for axes, key, mat, label in zip(ax, model_names, matrices, ["HSV + LBP / SVM", "MobileNetV2 / fine-tuned"]):
        axes.imshow(mat, cmap="YlGnBu", vmin=0, vmax=vmax)
        for i in range(6):
            for j in range(6):
                axes.text(j, i, int(mat[i,j]), ha="center", va="center", fontsize=10,
                          color="white" if mat[i,j] > vmax*.55 else "#15283c")
        axes.set_xticks(range(6), labels, rotation=42, ha="right", fontsize=9)
        axes.set_yticks(range(6), labels, fontsize=9)
        axes.set(xlabel="Predicted class", ylabel="True class", title=label)
    fig.savefig(out/"confusion_matrices.png", dpi=180)
    plt.close(fig)
    with (out/"per_class_f1.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["class", "svm_f1", "mobilenet_f1"])
        w.writerows(zip(labels, m["svm"]["per_class_f1"], m["mobilenet"]["per_class_f1"]))
    f, ax = plt.subplots(figsize=(8.5,4.2), constrained_layout=True)
    x = np.arange(6)
    ax.bar(x-.18, m["svm"]["per_class_f1"], .36, label="SVM", color="#de9e35")
    ax.bar(x+.18, m["mobilenet"]["per_class_f1"], .36, label="MobileNetV2", color="#196d72")
    ax.set(xticks=x, xticklabels=labels, ylim=(0,1.05), ylabel="Test F1")
    ax.legend(); ax.grid(axis="y",alpha=.22)
    f.savefig(out/"per_class_f1.png", dpi=180)
    plt.close(f)

    # Generate report directly from measured test metrics.
    c = canvas.Canvas("report.pdf", pagesize=A4)
    c.setTitle("CV-017 | Waste sorting")
    ink, accent, pale = "#263c39", "#196d72", "#eef5f0"
    def txt(x,y,t,size=10.4,bold=False,color=ink):
        c.setFillColor(HexColor(color)); c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        c.drawString(x,y,t)
    def header(page, title):
        c.setFillColor(HexColor(accent)); c.rect(0,800,595,42,fill=1,stroke=0)
        txt(39,815,"COM404   |   COMPUTER VISION   |   CV-017",10,True,"#ffffff")
        txt(39,770,title,23,True)
        txt(39,747,"Fadhil Hamza Sattar Mohammed Al-Aridhi",11,False)
        c.setStrokeColor(HexColor(accent));c.line(39,735,556,735)
        txt(39,25,"AL-FARABI UNIVERSITY  /  Waste classification",9)
        txt(525,25,f"{page} / 2",9,True)
    def section(y,t): txt(39,y,t,13,True,accent)
    header(1,"Waste sorting from images")
    section(704,"01   Problem")
    txt(39,685,"Classify a single waste item into six material categories using an image.")
    txt(39,669,"Compare a handcrafted descriptor and SVM with a pretrained, fine-tuned CNN.")
    section(640,"02   Data and evaluation")
    txt(39,621,"TrashNet (Thung and Yang): 2,527 images from six classes, downloaded from the")
    txt(39,605,"authors' Hugging Face archive. A stratified 70/15/15 split uses seed 17.")
    cols = [39,170,270,370,467]
    for x,t in zip(cols,["CLASS","TRAIN","VAL.","TEST","AUG. TRAIN"]): txt(x,582,t,9,True,accent)
    for i,name in enumerate(labels):
        y=563-17*i
        if i%2==0:
            c.setFillColor(HexColor(pale));c.rect(37,y-4,520,17,fill=1,stroke=0)
        vals=[name]+[str(m["counts"][k][i]) for k in ("train","validation","test","augmented_train")]
        for x,t in zip(cols,vals):txt(x,y,t,9.5)
    section(438,"03   Methods")
    txt(39,418,"SVM: resize to 128 x 128, combine 48 HSV histogram values and 256 local binary")
    txt(39,402,"pattern bins. Standardize features and train a class-weighted RBF SVM.")
    txt(39,386,f"Validation macro-F1 selected C = {m['svm_C']:g} from 0.5, 2, 8 and 32.")
    txt(39,362,"CNN: ImageNet MobileNetV2; freeze the trunk through block_14_add and cache its")
    txt(39,346,"outputs. Train a new six-class classifier, then fine-tune the last blocks using Adam")
    txt(39,330,"at 0.0001. Batch-normalization statistics remain fixed; validation loss selects")
    txt(39,314,"fine-tuning weights. Small training classes receive extra rotated/flipped images")
    txt(39,298,"with brightness variation. Validation and test images are unaugmented.")
    section(267,"04   Held-out test results")
    for x,name,key in [(39,"SVM","svm"),(302,"MobileNetV2","mobilenet")]:
        c.setFillColor(HexColor(pale));c.roundRect(x,185,248,65,7,fill=1,stroke=0)
        txt(x+12,233,name,11,True,accent)
        txt(x+12,209,f"{m[key]['accuracy']:.1%} accuracy",18,True)
        txt(x+12,193,f"Macro F1 = {m[key]['macro_f1']:.3f}",10)
    txt(39,156,"Data: https://huggingface.co/datasets/garythung/trashnet",9)
    txt(39,143,"Original: https://github.com/garythung/trashnet",9)
    txt(39,130,"Assigned Kaggle link: https://www.kaggle.com/datasets/asdasdasdasdas/garbage-classification",8)
    txt(39,104,"Model reference: https://keras.io/api/applications/mobilenet/ (ImageNet weights).",9)
    txt(39,88,"AI disclosure: ChatGPT assisted with code, testing, documentation and report generation.",9)
    c.showPage()
    header(2,"Error patterns and limits")
    section(705,"05   Confusion matrices")
    im=ImageReader(str(out/"confusion_matrices.png"));iw,ih=im.getSize()
    sw=516;sh=sw*ih/iw
    c.drawImage(im,39,688-sh,sw,sh)
    section(442,"06   F1 by material")
    for x,t in zip([39,232,380],["CLASS","SVM","MOBILENETV2"]):txt(x,421,t,10,True,accent)
    for i,l in enumerate(labels):
        for x,t in zip([39,232,380],[l,f"{m['svm']['per_class_f1'][i]:.3f}",f"{m['mobilenet']['per_class_f1'][i]:.3f}"]):
            txt(x,402-i*17,t,10)
    section(282,"07   Interpretation and error costs")
    diff=(m["mobilenet"]["accuracy"]-m["svm"]["accuracy"])*100
    txt(39,263,f"MobileNetV2 accuracy differs from SVM by {diff:+.1f} percentage points.")
    for y,key,mat in [(244,"SVM",matrices[0]),(228,"MobileNetV2",matrices[1])]:
        off=mat.copy();np.fill_diagonal(off,0)
        i,j=np.unravel_index(off.argmax(),off.shape)
        txt(39,y,f"{key}: strongest confusion is {labels[i]} into {labels[j]} ({off[i,j]} images).")
    txt(39,205,f"Trash routed into recycling: {20-matrices[0][5,5]}/20 (SVM) vs {20-matrices[1][5,5]}/20 (CNN), risking contamination.")
    txt(39,189,"Glass sent to paper/plastic sorting can introduce shards; recyclables sent to trash")
    txt(39,173,"lose recoverable value. Actual plant costs depend on equipment and material prices.")
    txt(39,157,"No monetary costs are claimed; the assessment is qualitative.")
    section(126,"08   Limitations")
    txt(39,108,"Small, imbalanced dataset with relatively clean backgrounds; one random split.")
    txt(39,92,"Results may not generalize to mixed, dirty, occluded or crushed waste on a conveyor.")
    txt(39,76,"The test set is held out; no test augmentation. No real-time throughput test was run.")
    c.save()
