import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Chargement
print("Chargement des données...")
# le fichier est bien à côté du script
data = pd.read_csv("acs2015_census_tract_data.csv")

# 2. NETTOYAGE DES LIGNES VIDES ( "Input X contains NaN")
# On supprime les lignes qui ont des trous AVANT de séparer quoi que ce soit
# Comme ça, on est sûr que Income et les autres colonnes sont propres
print(f"Taille avant nettoyage : {data.shape}")
data = data.dropna()
print(f"Taille après nettoyage : {data.shape}")

# 3. CRÉATION DE LA RÉPONSE (y) GRÂCE À LA COLONNE INCOME
# La logique demandée : >50K = 0, <=50K = 1
# Donc si le revenu est inférieur ou égal à 50000, ça vaut 1 (Vrai), sinon 0.
y = (data['Income'] <= 50000).astype(int)

print("\nDistribution des classes (0 = Riche, 1 = Moins riche) :")
print(y.value_counts())

# 4. CRÉATION DES EXERCICES (X)
# Maintenant que 'y' a mémorisé la réponse, on retire 'Income' de 'X'
# pour que l'ordinateur ne triche pas.
# On retire aussi les ID (CensusTract) et les lieux (State, County) pour simplifier le calcul
X = data.drop(columns=['Income', 'CensusTract', 'State', 'County'], errors='ignore')

from sklearn.preprocessing import StandardScaler

# On garde les noms de colonnes pour plus tard
cols = X.columns
scaler = StandardScaler()

# On transforme X pour que toutes les colonnes aient le même poids
X = scaler.fit_transform(X)
#  Remettre en DataFrame pour garder les noms
X = pd.DataFrame(X, columns=cols)

# Ensuite tu fais ton split comme d'habitude...
X_train, X_test, y_train, y_test = train_test_split(X, y)


# 5. SPLIT (Examen vs Entraînement)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 6. MODÈLE KNN
print("\nEntraînement du modèle en cours...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# 7. RÉSULTATS
print(f"Score Train: {knn.score(X_train, y_train):.4f}")
print(f"Score Test: {knn.score(X_test, y_test):.4f}")

print("\nMatrice de confusion :")
# [Vrais Riches  Faux Riches]
# [Faux Pauvres  Vrais Pauvres]
print(confusion_matrix(y_test, knn.predict(X_test)))

from sklearn.metrics import classification_report

# ACCURACY (ton code d'entraînement)...
y_pred = knn.predict(X_test)

# AJOUTONS CECI :
print("\n--- Rapport de Classification ---")
print(classification_report(y_test, y_pred))


from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
import graphviz 
from sklearn import tree

# Classifieur constant (Dummy) pour avoir une référence 
from sklearn.dummy import DummyClassifier
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
print(f"Score Dummy (référence): {dummy.score(X_test, y_test)}")

# GridSearch pour Arbre de décision 
param_grid = {
    'max_depth': [5, 10, 15],
    'criterion': ['entropy', 'gini']
}
dt = DecisionTreeClassifier()
grid_dt = GridSearchCV(dt, param_grid, cv=5)
grid_dt.fit(X_train, y_train)

print("Meilleurs paramètres Arbre :", grid_dt.best_params_)
best_dt = grid_dt.best_estimator_
print(f"Score Arbre Optimisé : {best_dt.score(X_test, y_test)}")

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
import graphviz 
from sklearn import tree

# Classifieur constant (Dummy) pour avoir une référence 
from sklearn.dummy import DummyClassifier
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
print(f"Score Dummy (référence): {dummy.score(X_test, y_test)}")

# GridSearch pour Arbre de décision 
param_grid = {
    'max_depth': [5, 10, 15],
    'criterion': ['entropy', 'gini']
}
dt = DecisionTreeClassifier()
grid_dt = GridSearchCV(dt, param_grid, cv=5)
grid_dt.fit(X_train, y_train)

print("Meilleurs paramètres Arbre :", grid_dt.best_params_)
best_dt = grid_dt.best_estimator_
print(f"Score Arbre Optimisé : {best_dt.score(X_test, y_test)}")


from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import pickle

# --- Random Forest ---
# Recherche du paramètre 'p' (max_features) et 'B' (n_estimators) [cite: 83, 88]
rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
rf.fit(X_train, y_train)

print(f"OOB Score RF: {rf.oob_score_}") 
print(f"Test Score RF: {rf.score(X_test, y_test)}")

# --- Boosting (Gradient Boosting) ---
# Paramètres importants : learning_rate, n_estimators [cite: 93]
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, 
                                validation_fraction=0.1, n_iter_no_change=5) 
gb.fit(X_train, y_train)
print(f"Test Score Boosting: {gb.score(X_test, y_test)}")

# Comparaison et Sauvegarde [cite: 63]
# Supposons que le Random Forest (rf) soit le meilleur
with open('census.pkl', 'wb') as file:
    pickle.dump(rf, file)
print("Modèle sauvegardé sous census.pkl")

from sklearn.metrics import roc_curve, auc

# Importance des variables [cite: 103]
importances = rf.feature_importances_
# Créer un DataFrame pour visualiser les top features
feature_imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
print(feature_imp_df.sort_values(by='Importance', ascending=False).head(10))

# Courbe ROC [cite: 111]
y_prob_rf = rf.predict_proba(X_test)[:, 1] # Probabilité de la classe 1
fpr, tpr, thresholds = roc_curve(y_test, y_prob_rf)
roc_auc = auc(fpr, tpr) #[cite: 113]

plt.figure()
plt.plot(fpr, tpr, label=f'Random Forest (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('Taux Faux Positifs')
plt.ylabel('Taux Vrais Positifs')
plt.title('Courbe ROC')
plt.legend(loc="lower right")
plt.show()

from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Chargement
df_mpg = pd.read_csv("auto-mpg.csv") # Assure-toi d'avoir le fichier

# Nettoyage : Supprimer le nom de la voiture 
# Gérer les valeurs manquantes '?' dans horsepower si nécessaire
df_mpg = df_mpg[df_mpg.horsepower != '?'] 
df_mpg['horsepower'] = df_mpg['horsepower'].astype(float)
df_mpg = df_mpg.drop('car name', axis=1, errors='ignore') 

X_mpg = df_mpg.drop('mpg', axis=1)
y_mpg = df_mpg['mpg']

print(df_mpg.isna().sum())

# Normalisation (StandardScaler) - Très important pour KNN ! [cite: 145]
scaler = StandardScaler()
X_mpg_scaled = scaler.fit_transform(X_mpg)


# Split
X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_mpg_scaled, y_mpg, test_size=0.2, random_state=42)
import numpy as np
from sklearn.impute import SimpleImputer

# Transformer en DataFrame (plus sûr)
X_train_m = pd.DataFrame(X_train_m)
X_test_m = pd.DataFrame(X_test_m)

# Remplacer les valeurs infinies par NaN
X_train_m.replace([np.inf, -np.inf], np.nan, inplace=True)
X_test_m.replace([np.inf, -np.inf], np.nan, inplace=True)

# Imputation
imputer = SimpleImputer(strategy='mean')
X_train_m = imputer.fit_transform(X_train_m)
X_test_m = imputer.transform(X_test_m)

print("NaN restants dans X_train :", np.isnan(X_train_m).sum())
print("NaN restants dans X_test :", np.isnan(X_test_m).sum())

from sklearn.impute import SimpleImputer

# Vérifier s'il y a des NaN
print("NaN dans X_train_m :", pd.DataFrame(X_train_m).isna().sum().sum())
print("NaN dans X_test_m :", pd.DataFrame(X_test_m).isna().sum().sum())

# Imputation des valeurs manquantes
imputer = SimpleImputer(strategy='mean')

X_train_m = imputer.fit_transform(X_train_m)
X_test_m = imputer.transform(X_test_m)

# Modèle KNN Regressor [cite: 123]
knn_reg = KNeighborsRegressor(n_neighbors=5)
knn_reg.fit(X_train_m, y_train_m)
y_pred_m = knn_reg.predict(X_test_m)

# Métriques [cite: 128-137]
mae = mean_absolute_error(y_test_m, y_pred_m)
mse = mean_squared_error(y_test_m, y_pred_m)
r2 = r2_score(y_test_m, y_pred_m)

print(f"MAE: {mae}")
print(f"MSE: {mse}")
print(f"R2 Score: {r2}")

# Sauvegarde [cite: 154]
with open('auto-mpg.pkl', 'wb') as file:
    pickle.dump(knn_reg, file)


