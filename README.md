## WSDM27_HDCS

Optimized implementation of HDCS for WSDM 2027.

Chaohua Yang, Kailiang Hao, Dugang Liu, Xing Tang, Xiuqiang He, Zhong Ming. **Hierarchical Differentiated Cross-scenario Sharing for Data-sparse Multi-scenario Recommendation.** In Proceedings of WSDM'27.

This version adds DCS initialization and joint fine-tuning to the original training procedure.

**Please cite our paper if you use this code. Thanks!**

## Requirement

See [requirements.txt](requirements.txt). For AliMama preprocessing or TFRecord input, install [requirements-data.txt](requirements-data.txt).

## Data Preprocessing

Download [AliMama](https://tianchi.aliyun.com/dataset/56) or [AliCCP](https://tianchi.aliyun.com/dataset/408) and place the data under `data/`.

```bash
# Process AliMama and convert to TFRecord
python datatransform/Alimama_preprocess.py
python datatransform/Alimama2tf.py

# Encode joined AliCCP CSV splits in data/ali-ccp/joined/
python datatransform/Aliccp_preprocess.py
```

## Usage

Run HDCS from the repository root.

```bash
# For AliMama
python trainer.py --dataset ali-mama --model dnn --cuda 0

# For AliCCP
python trainer.py --dataset ali-ccp --model dnn --cuda 0
```

## Variants

HDCS supports **DNN**, **DeepFM**, and **DCN** backbones. Set `--model` to `dnn`, `deepfm`, or `dcn`. Select the dataset with `--dataset ali-ccp` or `--dataset ali-mama`.

## Reference Results

Test results for jointly fine-tuned HDCS with seed 2022.

<table>
<thead>
  <tr>
    <th rowspan="3">Backbone</th>
    <th colspan="6">AliCCP</th>
    <th colspan="8">AliMama</th>
  </tr>
  <tr>
    <th colspan="3">AUC ↑</th><th colspan="3">Logloss ↓</th>
    <th colspan="4">AUC ↑</th><th colspan="4">Logloss ↓</th>
  </tr>
  <tr>
    <th>S1</th><th>S2</th><th>S3</th><th>S1</th><th>S2</th><th>S3</th>
    <th>S1</th><th>S2</th><th>S3</th><th>S4</th><th>S1</th><th>S2</th><th>S3</th><th>S4</th>
  </tr>
</thead>
<tbody>
  <tr>
    <th>DNN</th>
    <td>.6290</td><td>.6056</td><td>.6265</td><td>.1648</td><td>.1775</td><td>.1586</td>
    <td>.6307</td><td>.6274</td><td>.6343</td><td>.6394</td><td>.1992</td><td>.2000</td><td>.1938</td><td>.1915</td>
  </tr>
  <tr>
    <th>DeepFM</th>
    <td>.6286</td><td>.6035</td><td>.6263</td><td>.1647</td><td>.1779</td><td>.1586</td>
    <td>.6288</td><td>.6272</td><td>.6335</td><td>.6392</td><td>.1997</td><td>.2001</td><td>.1941</td><td>.1915</td>
  </tr>
  <tr>
    <th>DCN</th>
    <td>.6298</td><td>.6056</td><td>.6263</td><td>.1647</td><td>.1782</td><td>.1591</td>
    <td>.6302</td><td>.6262</td><td>.6337</td><td>.6391</td><td>.1992</td><td>.2003</td><td>.1939</td><td>.1915</td>
  </tr>
</tbody>
</table>

## Contact

For questions about the [paper](https://github.com/DID-Lab-SZU/HDCS), contact kailianghao12@gmail.com. Please open an issue for questions about this implementation.
