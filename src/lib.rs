//! Pure Rust DTW (Dynamic Time Warping) Library
//! Similar to Python's dtaidistance
//!
//! Usage: rustc dtw.rs -o dtw && ./dtw

use std::f64;
use std::collections::HashMap;

// ============================================================================
// 設定・構造体
// ============================================================================

/// DTW計算の設定
#[derive(Clone, Debug)]
pub struct DtwConfig {
    /// Sakoe-Chiba band幅（Noneの場合は制限なし）
    pub window: Option<usize>,
    /// 距離関数の種類
    pub distance_type: DistanceType,
    /// 正規化するかどうか
    pub normalize: bool,
}

impl Default for DtwConfig {
    fn default() -> Self {
        Self {
            window: None,
            distance_type: DistanceType::Euclidean,
            normalize: false,
        }
    }
}

impl DtwConfig {
    /// ウィンドウ制約付きの設定を作成
    pub fn with_window(window: usize) -> Self {
        Self {
            window: Some(window),
            ..Default::default()
        }
    }

    /// 正規化付きの設定を作成
    pub fn normalized() -> Self {
        Self {
            normalize: true,
            ..Default::default()
        }
    }
}

/// 距離関数の種類
#[derive(Clone, Debug, Copy, PartialEq)]
pub enum DistanceType {
    Euclidean,
    SquaredEuclidean,
    Manhattan,
}

/// DTW計算結果
#[derive(Debug, Clone)]
pub struct DtwResult {
    /// DTW距離
    pub distance: f64,
    /// ワーピングパス（オプション）
    pub path: Option<Vec<(usize, usize)>>,
    /// コスト行列（オプション）
    pub cost_matrix: Option<Vec<Vec<f64>>>,
}

// ============================================================================
// 基本関数
// ============================================================================

/// 2点間の距離を計算
#[inline]
fn point_distance(a: f64, b: f64, dist_type: DistanceType) -> f64 {
    match dist_type {
        DistanceType::Euclidean => (a - b).abs(),
        DistanceType::SquaredEuclidean => (a - b).powi(2),
        DistanceType::Manhattan => (a - b).abs(),
    }
}

/// DTW距離を計算（基本版）
pub fn dtw_distance(s1: &[f64], s2: &[f64], config: &DtwConfig) -> f64 {
    let n = s1.len();
    let m = s2.len();

    if n == 0 || m == 0 {
        return f64::INFINITY;
    }

    let mut dtw = vec![vec![f64::INFINITY; m + 1]; n + 1];
    dtw[0][0] = 0.0;

    let window = config.window.unwrap_or(usize::MAX);

    for i in 1..=n {
        let j_start = if window == usize::MAX {
            1
        } else {
            1.max((i as isize - window as isize) as usize)
        };
        let j_end = if window == usize::MAX {
            m
        } else {
            m.min(i + window)
        };

        for j in j_start..=j_end {
            let cost = point_distance(s1[i - 1], s2[j - 1], config.distance_type);
            dtw[i][j] = cost + dtw[i - 1][j].min(dtw[i][j - 1]).min(dtw[i - 1][j - 1]);
        }
    }

    let distance = dtw[n][m];

    if config.normalize {
        distance / (n + m) as f64
    } else if matches!(config.distance_type, DistanceType::SquaredEuclidean) {
        distance.sqrt()
    } else {
        distance
    }
}

/// DTW距離とワーピングパスを計算
pub fn dtw_with_path(s1: &[f64], s2: &[f64], config: &DtwConfig) -> DtwResult {
    let n = s1.len();
    let m = s2.len();

    if n == 0 || m == 0 {
        return DtwResult {
            distance: f64::INFINITY,
            path: None,
            cost_matrix: None,
        };
    }

    let mut dtw = vec![vec![f64::INFINITY; m + 1]; n + 1];
    dtw[0][0] = 0.0;

    let window = config.window.unwrap_or(usize::MAX);

    for i in 1..=n {
        let j_start = if window == usize::MAX {
            1
        } else {
            1.max((i as isize - window as isize) as usize)
        };
        let j_end = if window == usize::MAX {
            m
        } else {
            m.min(i + window)
        };

        for j in j_start..=j_end {
            let cost = point_distance(s1[i - 1], s2[j - 1], config.distance_type);
            dtw[i][j] = cost + dtw[i - 1][j].min(dtw[i][j - 1]).min(dtw[i - 1][j - 1]);
        }
    }

    // バックトラック
    let mut path = Vec::new();
    let mut i = n;
    let mut j = m;

    while i > 0 && j > 0 {
        path.push((i - 1, j - 1));
        let diag = dtw[i - 1][j - 1];
        let left = dtw[i][j - 1];
        let up = dtw[i - 1][j];

        if diag <= left && diag <= up {
            i -= 1;
            j -= 1;
        } else if left < up {
            j -= 1;
        } else {
            i -= 1;
        }
    }
    path.reverse();

    let distance = if matches!(config.distance_type, DistanceType::SquaredEuclidean) {
        dtw[n][m].sqrt()
    } else {
        dtw[n][m]
    };

    DtwResult {
        distance: if config.normalize { distance / (n + m) as f64 } else { distance },
        path: Some(path),
        cost_matrix: Some(dtw),
    }
}

/// 複数の時系列間のDTW距離行列を計算
pub fn dtw_distance_matrix(series: &[Vec<f64>], config: &DtwConfig) -> Vec<Vec<f64>> {
    let n = series.len();
    let mut matrix = vec![vec![0.0; n]; n];

    for i in 0..n {
        for j in i + 1..n {
            let dist = dtw_distance(&series[i], &series[j], config);
            matrix[i][j] = dist;
            matrix[j][i] = dist;
        }
    }
    matrix
}

/// 最近傍探索（1-NN）
pub fn dtw_nearest_neighbor(query: &[f64], candidates: &[Vec<f64>], config: &DtwConfig) -> (usize, f64) {
    let mut best_idx = 0;
    let mut best_dist = f64::INFINITY;

    for (idx, candidate) in candidates.iter().enumerate() {
        let dist = dtw_distance(query, candidate, config);
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    (best_idx, best_dist)
}

/// Lower Bound Keogh（高速化のための下界）
pub fn lb_keogh(s1: &[f64], s2: &[f64], window: usize) -> f64 {
    let n = s1.len();
    if n == 0 || s2.len() != n {
        return f64::INFINITY;
    }

    let mut upper = vec![f64::NEG_INFINITY; n];
    let mut lower = vec![f64::INFINITY; n];

    for i in 0..n {
        let start = if i >= window { i - window } else { 0 };
        let end = (i + window + 1).min(n);
        for j in start..end {
            upper[i] = upper[i].max(s2[j]);
            lower[i] = lower[i].min(s2[j]);
        }
    }

    let mut lb = 0.0;
    for i in 0..n {
        if s1[i] > upper[i] {
            lb += (s1[i] - upper[i]).powi(2);
        } else if s1[i] < lower[i] {
            lb += (lower[i] - s1[i]).powi(2);
        }
    }
    lb.sqrt()
}

/// DTW Barycenter Averaging (DBA)
pub fn dtw_barycenter(series: &[Vec<f64>], max_iter: usize, config: &DtwConfig) -> Vec<f64> {
    if series.is_empty() {
        return Vec::new();
    }

    let max_len = series.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_len == 0 {
        return Vec::new();
    }

    let mut barycenter = series[0].clone();
    if barycenter.len() < max_len {
        barycenter.resize(max_len, 0.0);
    }

    for _ in 0..max_iter {
        let mut assoc: Vec<Vec<f64>> = vec![Vec::new(); barycenter.len()];

        for s in series {
            let result = dtw_with_path(&barycenter, s, config);
            if let Some(path) = result.path {
                for (i, j) in path {
                    if i < barycenter.len() && j < s.len() {
                        assoc[i].push(s[j]);
                    }
                }
            }
        }

        for (i, points) in assoc.iter().enumerate() {
            if !points.is_empty() {
                barycenter[i] = points.iter().sum::<f64>() / points.len() as f64;
            }
        }
    }
    barycenter
}

/// サブシーケンスDTW
pub fn subsequence_dtw(query: &[f64], sequence: &[f64], config: &DtwConfig) -> (usize, f64) {
    let n = query.len();
    let m = sequence.len();

    if n == 0 || m == 0 || n > m {
        return (0, f64::INFINITY);
    }

    let mut best_pos = 0;
    let mut best_dist = f64::INFINITY;

    for start in 0..=(m - n) {
        let subseq: Vec<f64> = sequence[start..start + n].to_vec();
        let dist = dtw_distance(query, &subseq, config);
        if dist < best_dist {
            best_dist = dist;
            best_pos = start;
        }
    }
    (best_pos, best_dist)
}

/// 多次元DTW
pub fn dtw_multidimensional(s1: &[Vec<f64>], s2: &[Vec<f64>], config: &DtwConfig) -> f64 {
    let n = s1.len();
    let m = s2.len();

    if n == 0 || m == 0 {
        return f64::INFINITY;
    }

    let dim = s1[0].len();
    if dim == 0 || s2[0].len() != dim {
        return f64::INFINITY;
    }

    let mut dtw = vec![vec![f64::INFINITY; m + 1]; n + 1];
    dtw[0][0] = 0.0;

    let window = config.window.unwrap_or(usize::MAX);

    for i in 1..=n {
        let j_start = if window == usize::MAX { 1 } else { 1.max((i as isize - window as isize) as usize) };
        let j_end = if window == usize::MAX { m } else { m.min(i + window) };

        for j in j_start..=j_end {
            let cost: f64 = (0..dim)
                .map(|d| (s1[i - 1][d] - s2[j - 1][d]).powi(2))
                .sum::<f64>()
                .sqrt();
            dtw[i][j] = cost + dtw[i - 1][j].min(dtw[i][j - 1]).min(dtw[i - 1][j - 1]);
        }
    }
    dtw[n][m]
}

/// k-NN DTW分類
pub fn dtw_knn_classify(
    query: &[f64],
    train_data: &[Vec<f64>],
    train_labels: &[usize],
    k: usize,
    config: &DtwConfig,
) -> usize {
    let mut distances: Vec<(usize, f64)> = train_data
        .iter()
        .enumerate()
        .map(|(idx, series)| (idx, dtw_distance(query, series, config)))
        .collect();

    distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

    let mut label_counts = HashMap::new();
    for (idx, _) in distances.iter().take(k) {
        *label_counts.entry(train_labels[*idx]).or_insert(0) += 1;
    }

    *label_counts.iter().max_by_key(|&(_, count)| count).unwrap().0
}

// ============================================================================
// テスト
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtw_same_series() {
        let s = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let dist = dtw_distance(&s, &s, &DtwConfig::default());
        assert!((dist - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_dtw_different_series() {
        let s1 = vec![1.0, 2.0, 3.0];
        let s2 = vec![1.0, 2.0, 3.0, 4.0];
        let dist = dtw_distance(&s1, &s2, &DtwConfig::default());
        assert!(dist > 0.0);
    }

    #[test]
    fn test_dtw_path() {
        let s1 = vec![1.0, 2.0, 3.0];
        let s2 = vec![1.0, 2.0, 3.0];
        let result = dtw_with_path(&s1, &s2, &DtwConfig::default());
        assert_eq!(result.path.unwrap(), vec![(0, 0), (1, 1), (2, 2)]);
    }

    #[test]
    fn test_lb_keogh_lower_bound() {
        let s1 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let s2 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let lb = lb_keogh(&s1, &s2, 1);
        let dtw = dtw_distance(&s1, &s2, &DtwConfig::default());
        assert!(lb <= dtw + 1e-10);
    }
}

// ============================================================================
// メイン関数（デモ）
// ============================================================================

fn main() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║           Pure Rust DTW Library - Demo                       ║");
    println!("╚══════════════════════════════════════════════════════════════╝\n");

    let config = DtwConfig::default();

    // 1. 基本的なDTW距離
    println!("【1. 基本的なDTW距離計算】");
    let s1 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let s2 = vec![1.0, 2.0, 2.5, 4.0, 5.0, 6.0];
    let dist = dtw_distance(&s1, &s2, &config);
    println!("  Series 1: {:?}", s1);
    println!("  Series 2: {:?}", s2);
    println!("  DTW距離: {:.4}\n", dist);

    // 2. ワーピングパス
    println!("【2. ワーピングパス付きDTW】");
    let result = dtw_with_path(&s1, &s2, &config);
    println!("  距離: {:.4}", result.distance);
    if let Some(path) = &result.path {
        println!("  パス: {:?}\n", path);
    }

    // 3. 距離行列
    println!("【3. 距離行列】");
    let series = vec![
        vec![1.0, 2.0, 3.0],
        vec![1.0, 2.0, 4.0],
        vec![5.0, 6.0, 7.0],
    ];
    let matrix = dtw_distance_matrix(&series, &config);
    println!("  距離行列:");
    for row in &matrix {
        println!("    {:?}", row.iter().map(|x| format!("{:.2}", x)).collect::<Vec<_>>());
    }
    println!();

    // 4. 最近傍探索
    println!("【4. 最近傍探索】");
    let query = vec![1.5, 2.5, 3.5];
    let (idx, dist) = dtw_nearest_neighbor(&query, &series, &config);
    println!("  クエリ: {:?}", query);
    println!("  最近傍: series[{}] = {:?}, 距離: {:.4}\n", idx, series[idx], dist);

    // 5. Lower Bound Keogh
    println!("【5. Lower Bound Keogh】");
    let lb = lb_keogh(&s1, &s2[0..5].to_vec(), 1);
    let actual = dtw_distance(&s1, &s2[0..5].to_vec(), &config);
    println!("  LB_Keogh: {:.4}, 実際のDTW: {:.4}", lb, actual);
    println!("  LB <= DTW: {}\n", lb <= actual + 1e-10);

    // 6. DTW Barycenter
    println!("【6. DTW Barycenter】");
    let series_avg = vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
        vec![2.0, 3.0, 4.0, 5.0],
    ];
    let bc = dtw_barycenter(&series_avg, 10, &config);
    println!("  入力: {:?}", series_avg);
    println!("  重心: {:?}\n", bc.iter().map(|x| format!("{:.2}", x)).collect::<Vec<_>>());

    // 7. サブシーケンスDTW
    println!("【7. サブシーケンス探索】");
    let pattern = vec![3.0, 4.0, 5.0];
    let long = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let (pos, dist) = subsequence_dtw(&pattern, &long, &config);
    println!("  パターン: {:?}", pattern);
    println!("  系列: {:?}", long);
    println!("  ベストマッチ位置: {}, 距離: {:.4}\n", pos, dist);

    // 8. 多次元DTW
    println!("【8. 多次元DTW】");
    let traj1 = vec![vec![0.0, 0.0], vec![1.0, 1.0], vec![2.0, 2.0]];
    let traj2 = vec![vec![0.0, 0.0], vec![1.0, 1.0], vec![2.0, 2.0], vec![3.0, 3.0]];
    let md_dist = dtw_multidimensional(&traj1, &traj2, &config);
    println!("  軌跡1: {:?}", traj1);
    println!("  軌跡2: {:?}", traj2);
    println!("  多次元DTW距離: {:.4}\n", md_dist);

    // 9. k-NN分類
    println!("【9. k-NN DTW分類】");
    let train_data = vec![
        vec![1.0, 2.0, 3.0], vec![1.1, 2.1, 3.1],  // クラス0
        vec![5.0, 4.0, 3.0], vec![5.1, 4.1, 3.1],  // クラス1
    ];
    let train_labels = vec![0, 0, 1, 1];
    let test = vec![1.0, 2.0, 3.2];
    let predicted = dtw_knn_classify(&test, &train_data, &train_labels, 3, &config);
    println!("  学習データ: {:?}", train_data);
    println!("  ラベル: {:?}", train_labels);
    println!("  テスト: {:?} => 予測クラス: {}", test, predicted);

    println!("\n✓ すべてのデモが完了しました");
}