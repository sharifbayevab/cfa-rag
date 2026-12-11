#!/bin/bash
# E2 infrastructure (CPU only): DPR Wikipedia 100-word passages (psgs_w100, 21,015,324 passages, Dec-2018 dump)
# indexed with Anserini (Lucene BM25, k1=0.9 b=0.4 defaults).  No model calls.
set -euo pipefail
R=~/cfa_ext; cd $R/dl
ANS=1.0.0
[ -f psgs_w100.tsv.gz ] || curl -sSL -o psgs_w100.tsv.gz.part https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz && mv -n psgs_w100.tsv.gz.part psgs_w100.tsv.gz 2>/dev/null || true
sha256sum psgs_w100.tsv.gz | tee psgs_w100.sha256
[ -d jdk21 ] || { curl -sSL -o jdk21.tgz "https://api.adoptium.net/v3/binary/latest/21/ga/linux/aarch64/jdk/hotspot/normal/eclipse"; mkdir -p jdk21; tar xzf jdk21.tgz -C jdk21 --strip-components=1; }
[ -f anserini.jar ] || curl -sSL -o anserini.jar https://repo1.maven.org/maven2/io/anserini/anserini/$ANS/anserini-$ANS-fatjar.jar
ls -la anserini.jar; ./jdk21/bin/java -version
mkdir -p $R/e2/coll
if [ ! -f $R/e2/coll/DONE ]; then
python3 - <<'PY'
import gzip, json, os, csv, sys
R = os.path.expanduser("~/cfa_ext")
csv.field_size_limit(10**9)
n = 0; part = 0; out = None
with gzip.open(R + "/dl/psgs_w100.tsv.gz", "rt", encoding="utf-8", newline="") as f:
    rd = csv.reader(f, delimiter="\t")
    next(rd)
    for row in rd:
        if n % 2_000_000 == 0:
            if out: out.close()
            out = open(f"{R}/e2/coll/part{part:02d}.jsonl", "w"); part += 1
        pid, text, title = row[0], row[1], row[2]
        out.write(json.dumps({"id": pid, "contents": f'"{title}"\n{text}'}, ensure_ascii=False) + "\n"); n += 1
out.close(); open(R + "/e2/coll/DONE", "w").write(str(n)); print("passages", n)
PY
fi
if [ ! -f $R/e2/index/DONE ]; then
./jdk21/bin/java -Xmx6g -cp anserini.jar io.anserini.index.IndexCollection -collection JsonCollection -input $R/e2/coll -index $R/e2/index \
  -generator DefaultLuceneDocumentGenerator -threads 10 -storeRaw && touch $R/e2/index/DONE
fi
du -sh $R/e2/index; echo SETUP_DONE
