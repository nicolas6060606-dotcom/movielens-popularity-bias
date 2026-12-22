# MovieLens Latest Small

Run `python download_data.py` in the project root. It downloads the official archive via HTTPS and verifies both SHA-256 and the GroupLens MD5. The archive remains compressed. The code reads only `ratings.csv` and `movies.csv`, together with the source documentation during provenance inspection. The project ZIP omits the archive so a clean run fetches it again.

| Property | Value |
|---|---|
| Publisher | GroupLens Research, University of Minnesota |
| Snapshot generated | 2018-09-26 |
| Archive bytes | 978,202 |
| SHA-256 | `696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436` |
| GroupLens MD5 | `31a303aabbc519bd33d025e44d6c2570` |

GroupLens permits research use with attribution in publications, with no implied institutional endorsement. Data or derived-data redistribution is subject to the same conditions. Commercial or revenue-bearing use requires prior permission from GroupLens faculty. Refer to the official terms for the complete conditions. GroupLens calls Latest Small an education/development snapshot and may change the bytes under the stable URL. A mismatch stops the downloader and reader. If the URL changes, place a verified copy of this exact release at `data/ml-latest-small.zip` or treat the replacement as a distinct study. [GroupLens license and format notes](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) · [Dataset landing page](https://grouplens.org/datasets/movielens/latest/) · [GroupLens checksum](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip.md5) · [TensorFlow Datasets SHA-256 registry](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/movielens.txt)

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19. [DOI](https://doi.org/10.1145/2827872)
