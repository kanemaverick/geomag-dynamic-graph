"""Post-hoc S >= 50 example. No cooldown, merging or tuning; units are issue hours."""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import shutil
import opportunity as op
from opportunity import np,check,OUT,HERE


def generate():
    data = json.loads((OUT/"provenance.json").read_text(encoding="utf-8"))
    check(data["source_sha256"]==op.inputs(),"source changes")
    dst,ensemble = op.load_model()
    ready,labels = op.audit_labels(dst)
    # Exclusive categories 0..3. Never discard h1, even for the strict early score.
    category = labels.astype(int) @ np.array([1,2,3])
    check(np.bincount(category).tolist()==[14921,50,50,49],"four categories")
    ref = {r["model"]:int(r["n_raw_triggers"]) for r in op.read(op.ROOT/op.SUMMARY)
           if r["seed_basis"]=="ensemble_mean_[42, 123, 456]" and float(r["threshold_nT"])==-50}
    results = []
    for tag,h in (("S23",2),("S123",1)):
        for j,m in enumerate(op.MODELS):
            selected = op.scores(ensemble[j,ready],h)>=50.
            check(np.array_equal(selected,(ensemble[j,ready,h-1:]<=-50.).any(1)),"trigger")
            if h==1:
                check(selected.sum()==ref[m],"pre-cooldown trigger count "+m)
            bins = np.bincount(category[selected],minlength=4)
            results.append(dict(score=tag,model=m,n_eligible=len(category),score_cut_nT=50,
                                n_triggered=int(selected.sum()),no_cross_3h=int(bins[0]),
                                h1=int(bins[1]),h2=int(bins[2]),h3=int(bins[3])))
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="publish extra example only from study")
    write = parser.parse_args().write
    check(not write or HERE!=OUT,"distribution is read-only")
    records = generate()
    if write:
        # Keep every byte of the two primary result tables and PR table untouched.
        old = {s[66:]:s[:64] for s in (OUT/"SHA256SUMS").read_text().splitlines()}
        for name in ("metrics.csv","contrasts.csv","pr_curve.csv.gz","provenance.json"):
            check(op.digest(OUT/name)==old[name],"frozen output mismatch")
        (OUT/"threshold.csv").write_bytes(op.encode(records))
        for f in ("threshold.py","README.md","verify.py"):
            shutil.copyfile(HERE/f,OUT/f)
        files = (*op.FILES,"threshold.py","threshold.csv")
        (OUT/"SHA256SUMS").write_text("".join(op.digest(OUT/f)+"  "+f+"\n" for f in files),encoding="utf-8")
    op.compare_table(records,list(op.read(OUT/"threshold.csv")))
    print(op.encode(records).decode(),end="")
