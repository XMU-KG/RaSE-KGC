REPO_DIR="$( cd "$( dirname "$0" )" && pwd )"
BASE_DIR="${REPO_DIR}/data/wikidata5m"
mkdir -p ${BASE_DIR}

wget -O "${BASE_DIR}/wikidata5m_text.txt.gz" https://huggingface.co/datasets/intfloat/wikidata5m/resolve/main/wikidata5m_text.txt.gz
wget -O "${BASE_DIR}/wikidata5m_transductive.tar.gz" https://huggingface.co/datasets/intfloat/wikidata5m/resolve/main/wikidata5m_transductive.tar.gz
wget -O "${BASE_DIR}/wikidata5m_alias.tar.gz" https://huggingface.co/datasets/intfloat/wikidata5m/resolve/main/wikidata5m_alias.tar.gz

cd ${BASE_DIR}
tar xvfz "wikidata5m_transductive.tar.gz"
tar xvfz "wikidata5m_alias.tar.gz"
gunzip -k "wikidata5m_text.txt.gz"

echo "Done"