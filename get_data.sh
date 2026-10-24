#!/bin/sh
# Downloads the FlyWire v783 connectome (~136 MB) into data/.
#   Connectivity + neuron list: Shiu et al. 2024, github.com/philshiu/Drosophila_brain_model
#   Neuron annotations:         Schlegel et al. 2024, github.com/flyconnectome/flywire_annotations
set -e
cd "$(dirname "$0")"
mkdir -p data
curl -fL -o data/Connectivity_783.parquet https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/Connectivity_783.parquet
curl -fL -o data/Completeness_783.csv https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/Completeness_783.csv
curl -fL -o data/neuron_annotations.tsv https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv
echo "Done: data/ is ready."
