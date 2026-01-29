import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from lightgbm import plot_importance
# cargar dataset
df = pd.read_csv("variant_summary.txt", sep="\t", low_memory=False, dtype=str)

cols_needed = [
    "ClinicalSignificance",
    "ClinSigSimple",
    "GeneSymbol",
    "Type",
    "Chromosome",
    "Start",
    "Stop",
    "ReferenceAllele",
    "AlternateAllele",
    "ReviewStatus",
    "NumberSubmitters",
    "OriginSimple"
]

df = df[cols_needed].copy()

# quitar filas sin etiqueta simple
df = df[df["ClinSigSimple"].notna()]

# tipos numericos seguros
df["Start"] = pd.to_numeric(df["Start"], errors="coerce")
df["Stop"]  = pd.to_numeric(df["Stop"], errors="coerce")
df = df.dropna(subset=["Start", "Stop"])

# convertir NumberSubmitters a número (aunque luego lo borremos de X, sirve para análisis)
df["NumberSubmitters"] = pd.to_numeric(df["NumberSubmitters"], errors="coerce").fillna(0)

# Alelos como string
df["ReferenceAllele"] = df["ReferenceAllele"].astype(str)
df["AlternateAllele"] = df["AlternateAllele"].astype(str)

# features biologicas derivadas

# Longitud variante
df["VariantLength"] = (df["Stop"] - df["Start"]).abs()

df["VariantSizeCategory"] = pd.cut(
    df["VariantLength"],
    bins=[-1, 0, 20, 200, 1_000_000],
    labels=["SNV", "Indel pequeño", "Indel mediano", "Reordenamiento"]
)

def gc_content(allele):
    if isinstance(allele, str) and len(allele) > 0:
        return (allele.count("G") + allele.count("C")) / len(allele)
    return 0

df["Ref_GC"] = df["ReferenceAllele"].apply(gc_content)
df["Alt_GC"] = df["AlternateAllele"].apply(gc_content)
df["Delta_GC"] = df["Alt_GC"] - df["Ref_GC"]

# cambio nucleotido
df["NucChange"] = df["ReferenceAllele"] + ">" + df["AlternateAllele"]

# Transition / Transversion
def ts_tv(row):
    pur = ["A", "G"]
    pyr = ["C", "T"]
    ref = row["ReferenceAllele"]
    alt = row["AlternateAllele"]
    if len(ref) == 1 and len(alt) == 1:
        if (ref in pur and alt in pur) or (ref in pyr and alt in pyr):
            return "Transition"
        else:
            return "Transversion"
    return "Other"

df["TsTv"] = df.apply(ts_tv, axis=1)

# label encoding
cat_cols = [
    "GeneSymbol", "Type", "Chromosome", 
    "VariantSizeCategory", "NucChange", "TsTv"
    # Quitamos ReviewStatus y OriginSimple de aquí para no usarlos en el modelo
]

encoders = {}

for col in cat_cols:
    df[col] = df[col].astype(str)
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Etiqueta final
le_y = LabelEncoder()
df["ClinSigSimple"] = le_y.fit_transform(df["ClinSigSimple"])

# separacion X, y + feature de densidad segura

#Definimos columnas "Prohibidas" (Data Leakage / Metadatos administrativos)
leakage_cols = ["ReviewStatus", "NumberSubmitters", "OriginSimple"] 
raw_text_cols = ["ReferenceAllele", "AlternateAllele"]
targets = ["ClinicalSignificance", "ClinSigSimple"]

cols_to_drop = targets + raw_text_cols + leakage_cols

# creamos X asegurándonos de que las columnas existan antes de borrarlas
X = df.drop([c for c in cols_to_drop if c in df.columns], axis=1)
y = df["ClinSigSimple"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# INTEGRACIÓN: Feature "Gene Density" (Sin Leakage)
# calculamos la frecuencia de variantes por gen SOLO usando datos de TRAIN
print("Calculando densidad de variantes por gen (Gene Frequency)...")
gene_counts = X_train['GeneSymbol'].value_counts().to_dict()

# mapeamos al Train
X_train['gene_variant_frequency'] = X_train['GeneSymbol'].map(gene_counts)
# rellenamos nulos (genes que aparezcan solo 1 vez o errores) con 0
X_train['gene_variant_frequency'] = X_train['gene_variant_frequency'].fillna(0)

# mapeamos al Test (Usando el diccionario aprendido en Train)
X_test['gene_variant_frequency'] = X_test['GeneSymbol'].map(gene_counts)
# importante: Si en el Test hay un gen que NO estaba en el Train, se rellena con 0
X_test['gene_variant_frequency'] = X_test['gene_variant_frequency'].fillna(0)

# LIGHTGBM (Con Balanceo)
class_weights = {0: 1.5, 1: 1.0, 2: 8.0}
model = LGBMClassifier(
    n_estimators=5000,
    learning_rate=0.03,
    num_leaves=90,
    subsample=0.8,
    colsample_bytree=0.8,
    class_weight=class_weights, # <--- IMPORTANTE para poder predecir patogenicas
    n_jobs=-1,
    verbose=-1
)

print("Entrenando modelo...")
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric="multi_logloss",
    callbacks=[
        early_stopping(stopping_rounds=200),
        log_evaluation(period=200)
    ]
)

# evaluacion
print(f"\nMejor iteración: {model.best_iteration_}")

pred = model.predict(X_test)
proba = model.predict_proba(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, pred, target_names=le_y.classes_))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, pred))

try:
    roc = roc_auc_score(y_test, proba, multi_class="ovo")
    print("\nAUC ROC:", roc)
except Exception as e:
    print(f"No se pudo calcular ROC: {e}")

# figura 1: matriz de confusion 
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, pred)
# Normalizamos por fila para ver porcentajes (Recall)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=["Incierto", "Benigno", "Patogénico"],
            yticklabels=["Incierto", "Benigno", "Patogénico"])
plt.ylabel('Verdadero')
plt.xlabel('Predicho')
plt.title('Matriz de Confusión Normalizada (Recall por Clase)')
plt.show()

# figura 2: curvas ROC multiclase
# Binarizar las etiquetas para ROC
from sklearn.preprocessing import label_binarize
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
n_classes = y_test_bin.shape[1]

plt.figure(figsize=(10, 8))
colors = ['blue', 'green', 'red']
class_names = ["Incierto", "Benigno", "Patogénico"]

for i, color in zip(range(n_classes), colors):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], proba[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, lw=2,
             label='ROC curva de {0} (area = {1:0.2f})'.format(class_names[i], roc_auc))

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos (Recall)')
plt.title('Curvas ROC por Clase')
plt.legend(loc="lower right")
plt.show()

# figura 3: feature importance
plt.figure(figsize=(10, 8))
plot_importance(model, max_num_features=15, importance_type='split', height=0.5)
plt.title("Características más importantes del Modelo")
plt.show()
