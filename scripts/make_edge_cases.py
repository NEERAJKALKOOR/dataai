"""Write ad hoc edge-case datasets into a directory: python scripts/make_edge_cases.py DIR"""
import json
import sys
from pathlib import Path


def make(d: Path) -> list[Path]:
    d.mkdir(parents=True, exist_ok=True)
    w = {}
    w["wide_500.csv"] = ",".join(f"c{i}" for i in range(500)) + "\n" + "\n".join(
        ",".join(str((r * i) % 97) for i in range(500)) for r in range(30)) + "\n"
    w["dup_names.csv"] = "a,a,b,b,a\n1,2,3,4,5\n6,7,8,9,10\n"
    w["ragged.csv"] = "id,name,score\n1,ann,5\n2,bob\n3,cy,7,extra,more\n4,di,9\n"
    w["quoted_newlines.csv"] = 'id,comment\n1,"line one\nline two"\n2,"has, comma"\n3,"say ""hi"""\n'
    w["all_text.csv"] = "name,city,note\n" + "\n".join(f"n{i},city{i % 4},free text {i}" for i in range(40)) + "\n"
    w["unicode_headers.csv"] = "名前,город,prix_€,naïve\nア,Москва,1.5,x\nイ,Казань,2.5,y\nウ,Москва,3.5,x\n"
    w["leading_zero_ids.csv"] = "zip,amount\n" + "\n".join(f"{i:05d},{i * 3}" for i in range(1, 50)) + "\n"
    w["epoch_ts.csv"] = "ts,value\n" + "\n".join(f"{1700000000 + i * 86400},{i * 2.5}" for i in range(60)) + "\n"
    w["epoch_ms.csv"] = "created_ms,value\n" + "\n".join(f"{1700000000000 + i * 3600000},{i}" for i in range(60)) + "\n"
    w["european_decimals.csv"] = 'item;price;qty\n' + "\n".join(f"x{i};{i},50;{i % 5}" for i in range(1, 30)) + "\n"
    w["empty.csv"] = ""
    w["whitespace_only.csv"] = "\n\n   \n"
    w["header_only.csv"] = "a,b,c\n"
    w["single_column.csv"] = "v\n" + "\n".join(str(i) for i in range(25)) + "\n"
    w["constant.csv"] = "a,b\n" + "1,x\n" * 30
    w["blank_header_names.csv"] = ",,x\n1,2,3\n4,5,6\n"
    w["sql_keyword_cols.csv"] = "select,from,group,order,\"my col\",\"a\"\"b\"\n1,2,3,4,5,6\n7,8,9,10,11,12\n"
    w["negative_inf_nan.csv"] = "x,y\n1,inf\n-inf,2\nnan,3\n4,NaN\n"
    w["bool_mixed.csv"] = "flag,yn\nTRUE,yes\nfalse,no\nTrue,Y\nFALSE,N\n"
    w["huge_numbers.csv"] = "big,small\n1e300,1e-300\n9999999999999999999999,0.0000001\n3,4\n"
    w["null_bytes.csv"] = "a,b\n1,x\x00y\n2,z\n"
    w["injection_names.csv"] = "x'; DROP TABLE t;--,\"<script>alert(1)</script>\"\n1,2\n3,4\n"
    w["crlf_cr_only.csv"] = "a,b\r1,2\r3,4\r5,6\r"
    w["trailing_commas.csv"] = "a,b,\n1,2,\n3,4,\n"
    for k, v in w.items():
        (d / k).write_bytes(v.encode("utf-8"))
    (d / "bom_utf16.csv").write_bytes("a,b\n1,2\n3,4\n".encode("utf-16"))
    (d / "bad_json.json").write_text("{not json")
    (d / "empty_array.json").write_text("[]")
    (d / "scalar.json").write_text("42")
    (d / "deep_nested.json").write_text(json.dumps([{"a": {"b": {"c": {"d": i}}}, "l": [1, 2]} for i in range(20)]))
    (d / "fake.xlsx").write_text("not an excel file")
    (d / "binary.bin").write_bytes(bytes(range(256)) * 10)
    return sorted(d.iterdir())


if __name__ == "__main__":
    for p in make(Path(sys.argv[1])):
        print(p)
