#!/usr/bin/env python3
"""Instrument the two published replay products in memory, on trusted code only."""
import ast
import collections
from pathlib import Path
import warnings
import numpy as np

BASE=Path(__file__).resolve().parents[1]/"replay"
SRC="replay/src/offline.py"


def run():
    if not __debug__:
        raise RuntimeError("enable assertions")
    ns={"__name__":"offline","__file__":SRC}
    source=(BASE/"src/offline.py").read_bytes()
    exec(compile(source,SRC,"exec"),ns)
    ns["ROOT"]=BASE
    vals,target,_=ns["restore"]()
    tree=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=="discrete_stats")
    lines=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.BinOp) and isinstance(n.op,ast.MatMult)]
    if len(lines)!=2:
        raise RuntimeError("changed replay source")
    totals=collections.Counter()
    sizes=collections.Counter()
    warn=collections.Counter()

    def product(left,right,line):
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            got=left@right
        for w in log:
            warn[line,w.category.__name__,str(w.message)]+=1
        # Multiplicities and twice the rank counts are exact small integers.
        if not (left.shape[1]==right.shape[0]==53 and np.all(left==np.rint(left)) and
                np.all(2*right==np.rint(2*right)) and np.all(left>=0) and np.all(left.sum(1)==53)
                and np.min(right)>=0 and np.max(right)<=2016):
            raise ValueError("unexpected input, line "+str(line))
        ref=np.einsum("ij,j...->i...",left.astype("i8"),np.rint(2*right).astype("i8"),optimize=False)
        if not np.array_equal(2*got,ref):
            raise ArithmeticError("nonfinite or unequal product, line "+str(line))
        totals[line]+=1
        sizes[line]+=got.size
        return got

    class Probe(ast.NodeTransformer):
        def visit_BinOp(self,node):
            if isinstance(node.op,ast.MatMult):
                return ast.copy_location(ast.Call(ast.Name("product",ast.Load()),
                    [node.left,node.right,ast.Constant(node.lineno)],[]),node)
            return self.generic_visit(node)

    ns["product"]=product
    code=ast.fix_missing_locations(ast.Module([Probe().visit(tree)],type_ignores=[]))
    exec(compile(code,SRC,"exec"),ns)
    ns["annual"](vals,target)
    for k in sorted(warn):
        print("Warning occurrences",*k,warn[k])
    for line in sorted(lines):
        if totals[line]!=80:
            raise ValueError("batch count")
        print("PASS",SRC,"line",line,"batches",totals[line],"exact elements",sizes[line])
    print("PASS 53-block counts, integer and half-rank verification. Warnings depend on platform and run.")


if __name__=="__main__":
    run()
