"""只读复核。按标准 Python 顺序执行 notebook 单元，未启动 Jupyter 内核。"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parent


def verify_hashes():
    lines = (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    seen = set()
    for line in lines:
        digest, name = line.split("  ", 1)
        if Path(name).name != name or name in seen:
            raise ValueError("非法路径或重复清单项")
        seen.add(name)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError("校验不通过 " + name)
    if seen != {"lab.ipynb","lab.py","test_lab.py","export_npz.py","forecast.npz",
                "density.csv","prefix.csv","results.txt","README.md","SOURCES.md"}:
        raise ValueError("清单不完整")


def run_notebook():
    note = json.loads((ROOT/"lab.ipynb").read_text(encoding="utf-8"))
    if note["nbformat"] != 4 or len({c["id"] for c in note["cells"]}) != len(note["cells"]):
        raise ValueError("notebook 格式异常")
    namespace = {"__name__":"__main__"}
    previous, captured = Path.cwd(), []
    try:
        os.chdir(ROOT)
        for cell in note["cells"]:
            if cell["cell_type"] != "code":
                continue
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile("".join(cell["source"]), "lab.ipynb", "exec"), namespace)
            recorded = "".join("".join(p["text"]) for p in cell["outputs"])
            if output.getvalue() != recorded:
                raise ValueError("保存的单元输出不一致 " + cell["id"])
            captured.append(output.getvalue())
    finally:
        os.chdir(previous)
    return namespace, "".join(captured)


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_hashes()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cls.lab = runpy.run_path(str(ROOT/"lab.py"), run_name="__main__")
        cls.script_text = out.getvalue()

    def test_notebook_and_console(self):
        other, text = run_notebook()
        self.assertEqual(self.script_text, text)
        self.assertEqual(text, (ROOT/"results.txt").read_text(encoding="utf-8"))
        np = other["np"]
        for key in ("raw","y","rmse","mae","r","R","dynamic_R","gap","pairs"):
            np.testing.assert_array_equal(other[key], self.lab[key])

    def test_predictions_and_scores(self):
        g = self.lab
        np = g["np"]
        self.assertEqual(g["seeds"], [42,123,456])
        self.assertEqual(g["raw"].shape, (9,3,17482,3))
        np.testing.assert_equal(g["raw"][0], np.broadcast_to(g["now"][:,None], (3,17482,3)))
        np.testing.assert_array_equal(g["y"][:-1,1:], g["y"][1:,:-1])
        for j, raw in enumerate(g["raw"]):
            f = (raw[0]+raw[1]+raw[2])/3
            for h in range(3):
                p, y = f[:,h], g["y"][:,h]
                mse = np.mean((p-y)**2)
                self.assertAlmostEqual(mse**.5, g["rmse"][j,h], places=10)
                self.assertAlmostEqual(np.mean(abs(p-y)), g["mae"][j,h], places=10)
                self.assertAlmostEqual(np.corrcoef(p,y)[0,1], g["r"][j,h], places=10)
        np.testing.assert_allclose(g["R"], [8.091045097,7.314179044,6.726448704,6.756403241,
            6.580835147,6.638214072,6.582070262,6.611936276,6.611778925], atol=1e-8,rtol=0)

    def test_verification_clock(self):
        g = self.lab
        a,b = g["a"],g["b"]
        self.assertEqual(a,g["k"])
        self.assertEqual(str(g["issue"][a]),"2024-05-11T00")
        self.assertEqual(str(g["goal"][a]),"2024-05-11T02")
        self.assertEqual(str(g["goal"][b]+g["hour"]),"2024-05-11T06")
        self.assertEqual(g["obs3"][a],-406)
        self.assertAlmostEqual(g["pred3"][a],-272.2269967,places=6)
        self.assertAlmostEqual(g["pred3"][b],-385.7492133,places=6)
        self.assertEqual(g["lag"],3)

    def test_calendar(self):
        g = self.lab
        np = g["np"]
        self.assertEqual(g["sizes"].tolist(), [109]+[168]*103+[69])
        sample = np.concatenate([np.flatnonzero(g["block"]==j) for j in g["draw"][0]])
        score = np.sqrt((g["error"][g["dyn"],sample]**2).mean(axis=0)).mean()
        self.assertAlmostEqual(score,g["dynamic_R"][0],places=10)
        np.testing.assert_allclose(g["intervals"][g["unit"]],
            [-.0264351468,-.0585295231,.0054724566], atol=2e-9,rtol=0)
        np.testing.assert_allclose(g["intervals"][g["perm"]],
            [-.0001573510,-.0217046388,.0240256915], atol=2e-9,rtol=0)

    def test_warning_rules(self):
        g = self.lab
        self.assertEqual(g["merge"]([1,25,49,74]),[[1,25,49],[74]])
        self.assertEqual(g["match"]([[1,23,24,26,48,50]],[26,51]),[(1,23,26)])
        self.assertEqual(g["match"]([[3],[4]],[5]),[(1,3,5)])
        self.assertEqual((len(g["events"]),len(g["triggers"]),g["alerts"],g["hits"],
                          g["early"],g["false"]),(50,84,46,33,10,13))
        self.assertEqual(g["np"].bincount(g["lead_end"]).tolist(),[0,23,8,2])
        self.assertEqual(len({e for _,_,e in g["pairs"]}),33)

    def test_density(self):
        g = self.lab
        self.assertEqual(len(g["gap"]),49)
        self.assertAlmostEqual(g["gap"].mean(),.0531423124128482,places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
