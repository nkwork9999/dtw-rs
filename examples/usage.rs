//! DTW (Dynamic Time Warping) ライブラリ使用例
//!
//! 実行方法:
//!   cargo run --example usage

use dtw_rs::{
    dtw_distance, dtw_with_path, dtw_distance_matrix,
    dtw_nearest_neighbor, dtw_knn_classify, lb_keogh,
    dtw_barycenter, subsequence_dtw, dtw_multidimensional,
    DtwConfig,
};

fn main() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║           DTW ライブラリ使用例                               ║");
    println!("╚══════════════════════════════════════════════════════════════╝\n");

    example_basic();
    example_path();
    example_distance_matrix();
    example_nearest_neighbor();
    example_knn_classification();
    example_lower_bound();
    example_barycenter();
    example_subsequence();
    example_multidimensional();

    println!("\n✓ すべての使用例が完了しました");
}

/// 1. 基本的なDTW距離計算
fn example_basic() {
    println!("【1】基本的なDTW距離計算");
    println!("─────────────────────────────────────────");
    
    let series1 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let series2 = vec![1.0, 2.0, 2.5, 4.0, 5.0, 6.0];
    
    // デフォルト設定
    let config = DtwConfig::default();
    let distance = dtw_distance(&series1, &series2, &config);
    
    println!("  時系列1: {:?}", series1);
    println!("  時系列2: {:?}", series2);
    println!("  DTW距離: {:.4}", distance);
    
    // ウィンドウ制約付き
    let config_window = DtwConfig::with_window(2);
    let distance_window = dtw_distance(&series1, &series2, &config_window);
    println!("  DTW距離 (window=2): {:.4}", distance_window);
    
    // 正規化DTW
    let config_norm = DtwConfig::normalized();
    let distance_norm = dtw_distance(&series1, &series2, &config_norm);
    println!("  正規化DTW距離: {:.4}\n", distance_norm);
}

/// 2. ワーピングパスの取得
fn example_path() {
    println!("【2】ワーピングパス付きDTW");
    println!("─────────────────────────────────────────");
    
    let s1 = vec![1.0, 2.0, 3.0, 4.0];
    let s2 = vec![1.0, 1.5, 2.0, 3.0, 4.0];
    
    let result = dtw_with_path(&s1, &s2, &DtwConfig::default());
    
    println!("  時系列1: {:?}", s1);
    println!("  時系列2: {:?}", s2);
    println!("  DTW距離: {:.4}", result.distance);
    
    if let Some(path) = &result.path {
        println!("  ワーピングパス: {:?}", path);
        println!("  パスの解釈:");
        for (i, j) in path {
            println!("    s1[{}]={:.1} <-> s2[{}]={:.1}", i, s1[*i], j, s2[*j]);
        }
    }
    println!();
}

/// 3. 距離行列の計算
fn example_distance_matrix() {
    println!("【3】複数時系列の距離行列");
    println!("─────────────────────────────────────────");
    
    let series = vec![
        vec![1.0, 2.0, 3.0],        // 上昇傾向
        vec![1.0, 2.0, 3.5],        // 上昇傾向（似ている）
        vec![3.0, 2.0, 1.0],        // 下降傾向
        vec![5.0, 5.0, 5.0],        // 一定
    ];
    
    let matrix = dtw_distance_matrix(&series, &DtwConfig::default());
    
    println!("  時系列:");
    for (i, s) in series.iter().enumerate() {
        println!("    series[{}]: {:?}", i, s);
    }
    
    println!("\n  距離行列:");
    print!("          ");
    for i in 0..series.len() {
        print!("  s{}    ", i);
    }
    println!();
    
    for (i, row) in matrix.iter().enumerate() {
        print!("    s{}: ", i);
        for val in row {
            print!("{:6.2} ", val);
        }
        println!();
    }
    println!();
}

/// 4. 最近傍探索
fn example_nearest_neighbor() {
    println!("【4】最近傍探索 (1-NN)");
    println!("─────────────────────────────────────────");
    
    let database = vec![
        vec![1.0, 2.0, 3.0, 4.0],   // パターンA: 線形上昇
        vec![4.0, 3.0, 2.0, 1.0],   // パターンB: 線形下降
        vec![1.0, 4.0, 1.0, 4.0],   // パターンC: 振動
        vec![2.5, 2.5, 2.5, 2.5],   // パターンD: 一定
    ];
    
    let query = vec![1.2, 2.1, 3.0, 3.9];  // パターンAに似ている
    
    let (best_idx, best_dist) = dtw_nearest_neighbor(&query, &database, &DtwConfig::default());
    
    println!("  データベース:");
    for (i, s) in database.iter().enumerate() {
        println!("    [{}]: {:?}", i, s);
    }
    println!("\n  クエリ: {:?}", query);
    println!("  最近傍: データベース[{}] = {:?}", best_idx, database[best_idx]);
    println!("  距離: {:.4}\n", best_dist);
}

/// 5. k-NN分類
fn example_knn_classification() {
    println!("【5】k-NN DTW分類");
    println!("─────────────────────────────────────────");
    
    // 学習データ
    let train_data = vec![
        // クラス0: 上昇パターン
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.1, 2.1, 3.1, 4.1],
        vec![0.9, 1.9, 2.9, 3.9],
        // クラス1: 下降パターン
        vec![4.0, 3.0, 2.0, 1.0],
        vec![4.1, 3.1, 2.1, 1.1],
        vec![3.9, 2.9, 1.9, 0.9],
    ];
    let train_labels = vec![0, 0, 0, 1, 1, 1];
    
    // テストデータ
    let test_samples = vec![
        vec![1.0, 2.0, 3.0, 4.0],   // 明らかに上昇
        vec![4.0, 3.0, 2.0, 1.0],   // 明らかに下降
        vec![1.5, 2.5, 3.0, 3.5],   // 上昇気味
    ];
    
    println!("  学習データ: {} サンプル (クラス0: 上昇, クラス1: 下降)", train_data.len());
    
    for (i, test) in test_samples.iter().enumerate() {
        let predicted = dtw_knn_classify(test, &train_data, &train_labels, 3, &DtwConfig::default());
        let class_name = if predicted == 0 { "上昇" } else { "下降" };
        println!("  テスト{}: {:?} => クラス {} ({})", i + 1, test, predicted, class_name);
    }
    println!();
}

/// 6. Lower Bound Keogh (高速化)
fn example_lower_bound() {
    println!("【6】Lower Bound Keogh (枝刈り用下界)");
    println!("─────────────────────────────────────────");
    
    let s1 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let s2 = vec![1.0, 2.5, 3.0, 4.5, 5.0, 6.5, 7.0, 8.5];
    
    let lb = lb_keogh(&s1, &s2, 1);
    let actual_dtw = dtw_distance(&s1, &s2, &DtwConfig::default());
    
    println!("  時系列1: {:?}", s1);
    println!("  時系列2: {:?}", s2);
    println!("\n  LB_Keogh (window=1): {:.4}", lb);
    println!("  実際のDTW距離:       {:.4}", actual_dtw);
    println!("  LB <= DTW: {} (常にTrue)", lb <= actual_dtw + 1e-10);
    println!("\n  ※ LB_Keoghで明らかに遠い候補をスキップ可能\n");
}

/// 7. DTW Barycenter (時系列平均)
fn example_barycenter() {
    println!("【7】DTW Barycenter Averaging (DBA)");
    println!("─────────────────────────────────────────");
    
    let series = vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
        vec![2.0, 3.0, 4.0, 5.0],
        vec![0.0, 1.0, 2.0, 3.0],
    ];
    
    let barycenter = dtw_barycenter(&series, 10, &DtwConfig::default());
    
    println!("  入力時系列:");
    for (i, s) in series.iter().enumerate() {
        println!("    [{}]: {:?}", i, s);
    }
    
    println!("\n  DTW重心 (平均時系列):");
    println!("    {:?}", barycenter.iter().map(|x| format!("{:.2}", x)).collect::<Vec<_>>());
    println!("\n  ※ 時間軸のずれを考慮した平均\n");
}

/// 8. サブシーケンス探索
fn example_subsequence() {
    println!("【8】サブシーケンスDTW");
    println!("─────────────────────────────────────────");
    
    let long_series = vec![1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 4.0, 5.0, 6.0, 2.0, 3.0];
    let pattern = vec![8.0, 9.0, 10.0];
    
    let (position, distance) = subsequence_dtw(&pattern, &long_series, &DtwConfig::default());
    
    println!("  長い時系列: {:?}", long_series);
    println!("  検索パターン: {:?}", pattern);
    println!("\n  ベストマッチ位置: {} (インデックス)", position);
    println!("  マッチ部分: {:?}", &long_series[position..position + pattern.len()]);
    println!("  DTW距離: {:.4}\n", distance);
}

/// 9. 多次元DTW
fn example_multidimensional() {
    println!("【9】多次元時系列DTW");
    println!("─────────────────────────────────────────");
    
    // 2D軌跡データ
    let trajectory1 = vec![
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![2.0, 2.0],
        vec![3.0, 3.0],
    ];
    
    let trajectory2 = vec![
        vec![0.0, 0.0],
        vec![1.0, 0.5],
        vec![2.0, 1.5],
        vec![3.0, 3.0],
        vec![4.0, 4.0],
    ];
    
    let distance = dtw_multidimensional(&trajectory1, &trajectory2, &DtwConfig::default());
    
    println!("  軌跡1 (直線): ");
    for (i, p) in trajectory1.iter().enumerate() {
        println!("    t={}: ({:.1}, {:.1})", i, p[0], p[1]);
    }
    
    println!("\n  軌跡2 (曲線): ");
    for (i, p) in trajectory2.iter().enumerate() {
        println!("    t={}: ({:.1}, {:.1})", i, p[0], p[1]);
    }
    
    println!("\n  多次元DTW距離: {:.4}", distance);
}