# usage: loop4.sh TAG ETA radii...   env K L etc passed through.  Iterates the search adding violation points, then certifies.
TAG=$1; ETA=$2; shift 2; D=$(dirname $0)
for it in 1 2 3 4 5; do
  if [ -f $TAG.pkl.extra.npy ]; then EX="EXTRA=$TAG.pkl.extra.npy"; else EX=""; fi
  env $EX python3 $D/search4.py $TAG.pkl "$@" > ${TAG}_$it.log 2>&1
  grep -h "status\|local violations" ${TAG}_$it.log | cut -c1-200
  python3 $D/mkcert4.py $TAG.pkl $TAG.json $ETA && python3 $D/../verify4.py $TAG.json > ${TAG}_v$it.log 2>&1; tail -2 ${TAG}_v$it.log
  grep -q RESULT ${TAG}_v$it.log && break
done
