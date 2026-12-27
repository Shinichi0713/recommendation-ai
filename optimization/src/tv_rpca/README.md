# TV-RPCA (Total Variation Regularized Robust PCA) — TypeScript

観測行列 $Y$ を低ランク成分 $L$（背景）、スパース成分 $S$（前景）、および $S$ に対する
Total Variation（TV）正則化に分解する RPCA の TypeScript 実装です。外部ライブラリに依存せず、
行列演算・SVD（Jacobi 法）・SVT・ADMM・FISTA すべてを自前実装しています。

数学的な定式化と ADMM 更新式は同じフォルダの [`intro.md`](intro.md) に従っています。

## モデル

$$
\min_{L,S} \frac12\|Y - L - S\|_F^2
+ \lambda_L \|L\|_*
+ \lambda_S \|S\|_1
+ \lambda_{\mathrm{TV}}\|\nabla S\|_1
$$

$Y \in \mathbb{R}^{m\times n}$ は各列が 1 フレーム（$h\times w$ 画像をベクトル化、$m=hw$）の動画行列。
$\nabla$ は各フレームに対する前進差分勾配（2D）です。

ADMM（補助変数 $Z = \nabla S$）により、

1. $L$ 更新：特異値しきい値処理（SVT）
2. $Z$ 更新：ソフトしきい値処理
3. $S$ 更新：FISTA（滑らかな二次項＋L1 の近接勾配法）
4. $\Lambda$ 更新：双対変数の勾配昇法

を繰り返し解きます。

## ファイル構成

```
tv_rpca/
├── package.json
├── tsconfig.json
├── README.md
├── intro.md          # 数学的な定式化（既存）
├── src/
│   ├── index.ts      # エントリポイント（デモ実行）
│   ├── matrix.ts     # 行列演算・Jacobi固有値分解・SVD・SVT・soft thresholding
│   ├── operators.ts  # 2D勾配 ∇ とその共役（分散）
│   ├── admm.ts       # TV-RPCA の ADMM ソルバ
│   └── demo.ts       # 合成動画データによるデモ & PGM 画像出力
└── dist/             # ビルド出力（git 管理外推奨）
```

## はじめ方

```bash
# このフォルダに移動
cd optimization/src/tv_rpca

# 依存インストール（TypeScript のみ）
npm install

# TypeScript をコンパイル
npm run build

# デモ実行（合成動画で背景/前景分解）
npm run demo
```

デモは $64\times 64$ ピクセル・24 フレームの合成動画（低ランク背景＋移動する四角形の前景＋微小雑音）を生成し、
TV-RPCA で分解したあと `out/` ディレクトリに PGM 画像（`frame_Y_*.pgm`, `frame_L_*.pgm`, `frame_S_*.pgm`, `frame_Strue_*.pgm`）
を書き出します。PGM は GIMP、ImageMagick、あるいは Python (`matplotlib.pyplot.imread` 等) で開けます。

### npm がネットワークにつながらない場合

TypeScript はローカルにありません。以下のいずれかで入手してください。

```bash
# グローバルインストール（ネットワーク必要）
npm install -g typescript
tsc               # tsconfig.json に従ってコンパイル
node dist/index.js
```

## パラメータの意味

| パラメータ | 意味 | 目安 |
|---|---|---|
| `lambdaL` | 低ランク正則化（核ノルム）の重み | 大きいほど $L$ のランクが下がる |
| `lambdaS` | スパース正則化（L1）の重み | 大きいほど $S$ が疎になる |
| `lambdaTV` | TV 正則化 $\|\nabla S\|_1$ の重み | 大きいほど前景がピースワイズ定数（エッジ保存の平滑化） |
| `rho` | ADMM のペナルティ係数 | 1.0 前後から調整 |
| `maxIter` | 外側 ADMM の最大反復数 | 100〜200 |
| `tol` | 目的関数の相対変化で停止する閾値 | 1e-4 |
| `fistaIters` | $S$ 更新の内側 FISTA 反復数 | 50〜100 |

デモの既定値は `src/demo.ts` の `runDefaultDemo` にあります。`src/index.ts` から呼び出す際に上書き可能です。

## 成果物

`out/` に出力される PGM フレーム（第 0 / 中間 / 末尾フレーム）を比較すると、以下が確認できます。

- `frame_L_*.pgm`：抽出された背景（低ランク、滑らか）
- `frame_S_*.pgm`：抽出された前景（四角形オブジェクト、TV により輪郭が保たれた平滑化）
- `frame_Y_*.pgm`：入力観測（背景＋前景＋雑音）

コンソールには再構成誤差・$L$ の復元誤差・$S$ の復元誤差・推定ランク・疎性などが表示されます。

## ライセンス

MIT