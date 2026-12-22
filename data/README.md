# data/

`data/raw/` is git-ignored: datasets are never published from this repository.

## PhishVN (v4 primary)
Download PhishVN v3.1.1 from Mendeley Data (id b97hxbxtpd, doi 10.1016/j.dib.2026.113195, licence CC BY 4.0) and unzip so that
`data/raw/phishvn/` (or one sub-folder of it) contains `dataset_url.csv` and `url_duplicates.csv`. `find_base()` locates them.
Attribution: dataset authors; label sources NCSC Tin Nhiem Mang, ChongLuaDao, OpenPhish; benign sources Tranco and the .vn registry lists.
Not used: `attacks/` (text lures), the v3.0.0 results bundle.
The label is "listed by an anti-fraud feed", not "phishing". Outputs of this repository never contain URL text.

## GoEmotions / UIT-VSFC (v3 line)
Handled by Kaggle notebooks and `scripts/p02*`; see `docs/DATA_FORMAT.md`. `data/manifests/data_manifest.json` records the data versions.
