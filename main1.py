import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import os

# Create required folders if they don't exist
os.makedirs("../data", exist_ok=True)
os.makedirs("../graphs", exist_ok=True)

# 1- Load the original Facebook network
print("Loading the network...")
G_original = nx.read_edgelist("../data/facebook_combined.txt", nodetype=int)
print(f"Nodes: {G_original.number_of_nodes()}, Edges: {G_original.number_of_edges()}")

# 2- Identify suspicious bot-like nodes based on graph behavior
def identify_suspicious_bots(graph, num_bots=400):
    """
    تحديد العقد المشبوهة (المحتمل أن تكون bots) بناءً على سلوكها في الشبكة
    نستخدم معايير مثل:
    - Degree عالي جداً أو منخفض جداً
    - Clustering coefficient منخفض
    - نسبة عالية من الاتصالات مع عقد ذات degree عالي
    """
    degrees = dict(graph.degree())
    clustering = nx.clustering(graph)
    
    # حساب مقاييس للعقد
    node_scores = {}
    avg_degree = np.mean(list(degrees.values()))
    std_degree = np.std(list(degrees.values()))
    
    for node in graph.nodes():
        # احسب anomaly score لكل عقدة
        degree_anomaly = abs(degrees[node] - avg_degree) / (std_degree + 1)
        clustering_score = 1 - clustering[node]  # بots عادة عندها clustering منخفض
        
        # الجيران ذوي الـ degree العالي
        neighbors = list(graph.neighbors(node))
        if len(neighbors) > 0:
            avg_neighbor_degree = np.mean([degrees[n] for n in neighbors])
            neighbor_score = avg_neighbor_degree / (avg_degree + 1)
        else:
            neighbor_score = 0
        
        # مجموع النقاط
        node_scores[node] = degree_anomaly + clustering_score + neighbor_score
    
    # اختر أعلى num_bots عقدة مشبوهة
    sorted_nodes = sorted(node_scores.items(), key=lambda x: x[1], reverse=True)
    bot_ids = [node for node, score in sorted_nodes[:num_bots]]
    
    print(f"Identified {len(bot_ids)} suspicious bot-like nodes based on network behavior")
    return bot_ids

print("Identifying suspicious bot-like nodes...")
G_clean = G_original.copy()
bot_nodes = identify_suspicious_bots(G_clean, 400)

# Create labels (0 = human, 1 = bot)
labels = {node: 1 if node in bot_nodes else 0 for node in G_clean.nodes()}
print(f"Bots: {sum(labels.values())}, Humans: {len(labels) - sum(labels.values())}")

# 3- Extract node features
def get_features(G, node_labels):
    data = []
    deg = dict(G.degree())
    clust = nx.clustering(G)
    print("  Computing betweenness centrality...")
    bet = nx.betweenness_centrality(G, k=500)
    print("  Computing closeness centrality...")
    close = nx.closeness_centrality(G)
    print("  Computing pagerank...")
    pr = nx.pagerank(G)
    
    for node in G.nodes():
        data.append({
            'node': node,
            'degree': deg[node],
            'clustering': clust[node],
            'betweenness': bet.get(node, 0),
            'closeness': close[node],
            'pagerank': pr[node],
            'label': node_labels.get(node, 0)
        })
    return pd.DataFrame(data)

print("Extracting features from clean graph...")
df_clean = get_features(G_clean, labels)
df_clean.to_csv("../data/clean_features.csv", index=False)

# 4- Train Baseline Model
X = df_clean[['degree', 'clustering', 'betweenness', 'closeness', 'pagerank']]
y = df_clean['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_baseline = RandomForestClassifier(n_estimators=100, random_state=42)
model_baseline.fit(X_train, y_train)
pred = model_baseline.predict(X_test)

baseline_acc = accuracy_score(y_test, pred)
baseline_prec = precision_score(y_test, pred)
baseline_rec = recall_score(y_test, pred)
baseline_f1 = f1_score(y_test, pred)
print(f"\nBaseline → Accuracy: {baseline_acc:.3f}, Precision: {baseline_prec:.3f}, Recall: {baseline_rec:.3f}, F1: {baseline_f1:.3f}")

# 5- Structural Evasion Attack
print("\nPerforming Structural Evasion Attack...")
G_evasion = G_clean.copy()

# الـ bots تحاول تحسين مقاييسها بإضافة روابط بين أصدقائها
for bot in bot_nodes:
    friends = list(G_evasion.neighbors(bot))
    if len(friends) >= 10:
        # أضف روابط بين الأصدقاء لزيادة clustering coefficient
        num_edges_to_add = min(30, len(friends) * 2)
        for _ in range(num_edges_to_add):
            a, b = random.sample(friends, 2)
            if not G_evasion.has_edge(a, b):
                G_evasion.add_edge(a, b)

print("Extracting features after evasion attack...")
df_evasion = get_features(G_evasion, labels)
df_evasion.to_csv("../data/evasion_features.csv", index=False)

X_evasion = df_evasion[['degree', 'clustering', 'betweenness', 'closeness', 'pagerank']]
y_evasion = df_evasion['label']
pred_evasion = model_baseline.predict(X_evasion)

evasion_acc = accuracy_score(y_evasion, pred_evasion)
evasion_prec = precision_score(y_evasion, pred_evasion)
evasion_rec = recall_score(y_evasion, pred_evasion)
evasion_f1 = f1_score(y_evasion, pred_evasion)
print(f"Evasion → Accuracy: {evasion_acc:.3f}, Precision: {evasion_prec:.3f}, Recall: {evasion_rec:.3f}, F1: {evasion_f1:.3f}")

# 6- Graph Poisoning Attack
print("\nPerforming Graph Poisoning Attack...")
G_poison = G_original.copy()

# نضيف ضوضاء للبيانات التدريبية بتعديل سلوك عقد عادية
human_nodes = [n for n in G_poison.nodes()]
poison_humans = random.sample(human_nodes, min(300, len(human_nodes)))

# نجعل العقد العادية تتصرف بشكل مشبوه
for h in poison_humans:
    neighbors = list(G_poison.neighbors(h))
    potential_targets = [n for n in G_poison.nodes() if n != h and n not in neighbors]
    if len(potential_targets) > 0:
        extra = random.sample(potential_targets, min(random.randint(50, 100), len(potential_targets)))
        for f in extra:
            G_poison.add_edge(h, f)

# نحدد bots مرة أخرى في الشبكة المسممة
poison_labels = labels.copy()
print("Extracting features from poisoned graph...")
df_poison = get_features(G_poison, poison_labels)
df_poison.to_csv("../data/poison_features.csv", index=False)

X_poison = df_poison[['degree', 'clustering', 'betweenness', 'closeness', 'pagerank']]
y_poison = df_poison['label']

# تدريب نموذج على البيانات المسممة
model_poison = RandomForestClassifier(n_estimators=100, random_state=42)
model_poison.fit(X_poison, y_poison)

# اختبار النموذج المسمم على البيانات النظيفة
pred_poison_on_clean = model_poison.predict(X)
poison_acc = accuracy_score(y, pred_poison_on_clean)
poison_prec = precision_score(y, pred_poison_on_clean)
poison_rec = recall_score(y, pred_poison_on_clean)
poison_f1 = f1_score(y, pred_poison_on_clean)
print(f"Poisoning → Accuracy on clean: {poison_acc:.3f}, Precision: {poison_prec:.3f}, Recall: {poison_rec:.3f}, F1: {poison_f1:.3f}")

# 7- Draw and save visualizations
def draw_sample(G, node_labels, title, filename):
    sample_size = min(300, G.number_of_nodes())
    sample_nodes = random.sample(list(G.nodes()), sample_size)
    sub = G.subgraph(sample_nodes)
    
    # ألوان للعقد (أحمر للـ bots، أزرق للـ humans)
    node_colors = ['red' if node_labels.get(node, 0) == 1 else 'lightblue' 
                   for node in sub.nodes()]
    
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(sub, k=0.5, iterations=50)
    nx.draw(sub, pos, node_color=node_colors, node_size=30, 
            with_labels=False, edge_color='gray', alpha=0.6, width=0.5)
    plt.title(title, fontsize=16, fontweight='bold')
    
    # إضافة legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', 
                             markerfacecolor='red', markersize=10, label='Bot'),
                      Line2D([0], [0], marker='o', color='w', 
                             markerfacecolor='lightblue', markersize=10, label='Human')]
    plt.legend(handles=legend_elements, loc='upper right')
    
    plt.savefig(f"../graphs/{filename}.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: ../graphs/{filename}.png")

print("\nGenerating visualizations...")
draw_sample(G_clean, labels, "Baseline: Original Graph with Identified Bots", "1_baseline")
draw_sample(G_evasion, labels, "After Structural Evasion Attack", "2_evasion")
draw_sample(G_poison, poison_labels, "After Graph Poisoning Attack", "3_poisoning")

# 8- Final Results Summary
print("\n" + "="*80)
print("FINAL RESULTS SUMMARY:")
print("="*80)
print(f"\n1. BASELINE (No Attack):")
print(f"   Accuracy:  {baseline_acc:.3f}")
print(f"   Precision: {baseline_prec:.3f}")
print(f"   Recall:    {baseline_rec:.3f}")
print(f"   F1-Score:  {baseline_f1:.3f}")

print(f"\n2. STRUCTURAL EVASION ATTACK:")
print(f"   Accuracy:  {evasion_acc:.3f}  (Change: {evasion_acc - baseline_acc:+.3f})")
print(f"   Precision: {evasion_prec:.3f}  (Change: {evasion_prec - baseline_prec:+.3f})")
print(f"   Recall:    {evasion_rec:.3f}  (Change: {evasion_rec - baseline_rec:+.3f})")
print(f"   F1-Score:  {evasion_f1:.3f}  (Change: {evasion_f1 - baseline_f1:+.3f})")
print(f"   → Lower recall means bots evaded detection more successfully")

print(f"\n3. GRAPH POISONING ATTACK:")
print(f"   Accuracy:  {poison_acc:.3f}  (Change: {poison_acc - baseline_acc:+.3f})")
print(f"   Precision: {poison_prec:.3f}  (Change: {poison_prec - baseline_prec:+.3f})")
print(f"   Recall:    {poison_rec:.3f}  (Change: {poison_rec - baseline_rec:+.3f})")
print(f"   F1-Score:  {poison_f1:.3f}  (Change: {poison_f1 - baseline_f1:+.3f})")
print(f"   → Lower metrics mean poisoning degraded model performance")

print("\n" + "="*80)
print("FILES SAVED:")
print("   → ../data/clean_features.csv")
print("   → ../data/evasion_features.csv")
print("   → ../data/poison_features.csv")
print("   → ../graphs/1_baseline.png")
print("   → ../graphs/2_evasion.png")
print("   → ../graphs/3_poisoning.png")
print("="*80)

# 9- Additional Analysis
print("\n" + "="*80)
print("GRAPH STATISTICS:")
print("="*80)
print(f"\nOriginal Graph:")
print(f"   Nodes: {G_original.number_of_nodes()}")
print(f"   Edges: {G_original.number_of_edges()}")
print(f"   Avg Degree: {2*G_original.number_of_edges()/G_original.number_of_nodes():.2f}")
print(f"   Density: {nx.density(G_original):.6f}")

print(f"\nAfter Evasion Attack:")
print(f"   Nodes: {G_evasion.number_of_nodes()}")
print(f"   Edges: {G_evasion.number_of_edges()} (+{G_evasion.number_of_edges() - G_clean.number_of_edges()})")
print(f"   Avg Degree: {2*G_evasion.number_of_edges()/G_evasion.number_of_nodes():.2f}")
print(f"   Density: {nx.density(G_evasion):.6f}")

print(f"\nAfter Poisoning Attack:")
print(f"   Nodes: {G_poison.number_of_nodes()}")
print(f"   Edges: {G_poison.number_of_edges()} (+{G_poison.number_of_edges() - G_original.number_of_edges()})")
print(f"   Avg Degree: {2*G_poison.number_of_edges()/G_poison.number_of_nodes():.2f}")
print(f"   Density: {nx.density(G_poison):.6f}")
print("="*80)