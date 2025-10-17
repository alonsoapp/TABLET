Tables go here. To download all tables run:
1. Download all files (1.7 TB). All TABLET train sets build on each other, `Small` is a subset of `Medium` which is also
a subset of `Large`. You can download a smaller set and later expand it by downloading more parts. No need to re-download 
existing files. Merge all parts into the final dataset using the snippet in step 4.
```
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_001?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_002?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_003?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_004?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_005?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_006?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_007?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_008?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/dataset.tar.zst.part_009?download=true
wget https://huggingface.co/datasets/alonsoapp/TABLET-tables/resolve/main/checksums.sha256?download=true
```
2. Verify:
```
sha256sum -c checksums.sha256
```
Re-download any files that do not pass the check

3. Stream-extract without recombining
```
cat dataset.tar.zst.part_* | zstd -d -T0 | tar -xf -
```
4. Merge into the same directory using rsync
```
mv ./small/ ./resources/
rsync -zavhP --remove-source-files ./medium/tables/ ./resources/tables/
rsync -zavhP --remove-source-files ./large/tables/ ./resources/tables/
```

Once finished, the `./resources/tables/` the folder should look like this:
```
.
├── html
│         ├── highlighted
│         │         ├── ToTTo
│         │         │         ├── fetaqa
│         │         │         │         ├── dev
│         │         │         │         ├── test
│         │         │         │         └── train
│         │         │         └── totto
│         │         │             ├── dev
│         │         │             ├── test
│         │         │             └── train
│         │         └── TURL
│         │             ├── col_type
│         │             │         ├── dev
│         │             │         ├── test
│         │             │         └── train
│         │             ├── ent_link
│         │             │         ├── dev
│         │             │         ├── test
│         │             │         └── train
│         │             └── rel_extraction
│         │                 ├── dev
│         │                 ├── test
│         │                 └── train
│         └── raw
│             ├── HybridQA
│             ├── InfoTabs
│             ├── NSF
│             ├── PubTabNet
│             ├── StatCan
│             ├── TabFact
│             ├── TABMWP
│             ├── TAT-QA
│             ├── ToTTo
│             ├── TURL
│             ├── WikiBIO
│             └── WikiTableQuestions
└── img
          ├── highlighted
          │         ├── ToTTo
          │         │         ├── fetaqa
          │         │         │         ├── dev
          │         │         │         ├── test
          │         │         │         └── train
          │         │         └── totto
          │         │             ├── dev
          │         │             ├── test
          │         │             └── train
          │         └── TURL
          │             ├── col_type
          │             │         ├── dev
          │             │         ├── test
          │             │         └── train
          │             ├── ent_link
          │             │         ├── dev
          │             │         ├── test
          │             │         └── train
          │             └── rel_extraction
          │                 ├── dev
          │                 ├── test
          │                 └── train
          └── raw
              ├── HybridQA
              ├── InfoTabs
              ├── NSF
              ├── PubTabNet
              ├── StatCan
              ├── TabFact
              ├── TABMWP
              ├── TAT-QA
              ├── ToTTo
              ├── TURL
              ├── WikiBIO
              └── WikiTableQuestions
```