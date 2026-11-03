## Modèles

Seuls les modèles **convertis au format OpenVINO** sont versionnés
(`models/*_openvino_model/` : `.xml`, `.bin`, `metadata.yaml`) — ce sont eux que
le script charge à l'exécution.

Les poids PyTorch `models/*.pt` ne sont pas suivis par Git : ils ne servent qu'à
produire ces IR. Ultralytics les retélécharge seul depuis ses assets officiels
dès qu'un chemin `models/<nom>.pt` manque, et le fichier atterrit directement au
bon endroit — il n'y a donc rien à faire avant de relancer une conversion. La
commande d'export est donnée plus bas, section *Utilisation*.

## Vue en plan

Sous l'image, un bandeau montre la scène vue du dessus : une piste par zone,
graduée tous les 20 mètres.

Rien n'y est estimé. L'homographie de chaque zone (`ViewTransformer`) produit
déjà, pour chaque véhicule et chaque image, sa position réelle en mètres sur la
chaussée ; seule la composante longitudinale servait jusqu'ici, pour la vitesse.
La vue en plan se contente de dessiner ces mêmes coordonnées. La position
latérale est conservée non arrondie : sur une chaussée de 6 m, l'arrondi au
mètre du calcul de vitesse ne laisserait que six positions possibles.

Un point par véhicule, vert sous la limite de la zone et rouge au-dessus — seules
les infractions portent leur vitesse, sans quoi les étiquettes se recouvrent dès
que le trafic est dense. La traînée grise est la trajectoire métrique récente.

Le plan se lit comme l'image : le fond de la scène est à gauche, le plus près de
la caméra à droite, et **le véhicule en haut d'une piste est celui le plus à
droite à l'écran**. L'axe latéral est donc retourné à l'affichage : les
coordonnées brutes de l'homographie placent leur zéro du côté gauche de l'image,
ce qui inverserait la lecture.

Les deux échelles diffèrent volontairement. L'échelle longitudinale est déduite
de la largeur de l'image, pour que la zone la plus longue l'occupe entièrement ;
l'échelle latérale est plus serrée, sans quoi les trois pistes atteindraient
336 px de haut et la dernière sortirait de l'écran. Le plan est donc dilaté dans
le sens de la marche.

Réglages, dans `main()` :

| Constante | Rôle |
|---|---|
| `PLAN_PX_PER_M_X` | échelle longitudinale, calculée depuis la largeur de l'image |
| `PLAN_PX_PER_M_Y` | échelle latérale, en pixels par mètre |
| `PLAN_FRESH` | délai sans détection au-delà duquel un véhicule n'est plus dessiné |
| `PLAN_TRACE` | nombre de positions gardées par véhicule pour la traînée |
| `PLAN_MARGIN`, `PLAN_LABEL_H` | marges et hauteur des libellés |

`PLAN_FRESH` n'est pas un détail d'affichage : la purge des véhicules partis ne
passe que toutes les `STALE_AFTER` secondes, et sans ce filtre des points
immobiles restent sur le plan longtemps après le passage.

Les dimensions des pistes sont relues depuis `TARGETS` (`ZONE_SIZES`) : changer
la géométrie des zones suffit, le plan suit.

## Accélération GPU Intel (OpenVINO)

L'inférence peut être déportée sur un GPU intégré Intel via le backend OpenVINO
d'Ultralytics. Sur les iGPU Gen9 et supérieures (HD Graphics 6xx, UHD, Iris Xe),
le gain vient surtout du FP16, natif sur ce matériel.

Le paquet Python `openvino` embarque le plugin GPU, **mais pas le pilote**.
Sans le runtime OpenCL installé au niveau système, OpenVINO ne verra que le CPU
et l'inférence retombera silencieusement dessus.

### Linux (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install -y intel-opencl-icd clinfo
```

Vérification :

```bash
clinfo -l
# Platform #0: Intel(R) OpenCL Graphics
#  `-- Device #0: Intel(R) HD Graphics 620

python -c "import openvino as ov; print(ov.Core().available_devices)"
# ['CPU', 'GPU']
```

Si `available_devices` ne renvoie que `['CPU']` alors que `clinfo -l` liste bien
le GPU, vérifier l'accès au device node :

```bash
ls -l /dev/dri/renderD128     # le '+' indique une ACL logind active
id | grep -o render           # sinon : sudo usermod -aG render $USER puis reconnexion
```

Les dépôts Ubuntu embarquent une version de NEO (le runtime compute Intel)
qui a souvent un ou deux ans de retard. Pour un pilote plus récent, utiliser
le dépôt Intel :

```bash
wget -qO - https://repositories.intel.com/gpu/intel-graphics.key \
  | sudo gpg --dearmor -o /usr/share/keyrings/intel-graphics.gpg
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] \
  https://repositories.intel.com/gpu/ubuntu $(lsb_release -cs) client" \
  | sudo tee /etc/apt/sources.list.d/intel-gpu.list
sudo apt update && sudo apt install -y libze-intel-gpu1 libze1 intel-opencl-icd
```

### Windows (non testé)

Le runtime OpenCL est fourni directement par le pilote graphique Intel — il n'y a
rien à installer séparément.

1. Installer le pilote **Intel Arc & Iris Xe Graphics** (ou **Intel Graphics –
   Windows DCH**) depuis le centre de téléchargement Intel, ou via l'Intel Driver
   & Support Assistant. Les pilotes fournis par Windows Update ou par le
   constructeur du PC sont souvent trop anciens pour OpenVINO.
2. Redémarrer.
3. Vérifier depuis l'environnement Python du projet :

```powershell
python -c "import openvino as ov; print(ov.Core().available_devices)"
```

Si le GPU n'apparaît pas, contrôler la version du pilote dans le Gestionnaire de
périphériques : OpenVINO demande une build relativement récente (30.0.101.x ou
supérieure sur les générations récentes).

### Utilisation

Le modèle doit être exporté au format OpenVINO **avant** de pouvoir cibler le GPU.
Sur un fichier `.pt`, Ultralytics passe par PyTorch et ignore la cible Intel :

```python
from ultralytics import YOLO

# Une seule fois — produit le dossier yolov8n_openvino_model/
YOLO("yolov8n.pt").export(format="openvino", half=True)

model = YOLO("yolov8n_openvino_model/", task="detect")
results = model(frame, device="intel:gpu")
```

`half=True` produit un IR en FP16 : c'est le principal levier de performance sur
iGPU. L'INT8 n'apporte pas grand-chose avant Gen12 (pas de DP4a sur Gen9).

Le reste du pipeline supervision est inchangé :

```python
detections = sv.Detections.from_ultralytics(results[0])
```

### Vérifier que le GPU travaille vraiment

```bash
sudo apt install -y intel-gpu-tools
sudo intel_gpu_top
```

La ligne *Render/3D* doit monter pendant le traitement. Si elle reste à zéro,
l'inférence tourne sur le CPU malgré `device="intel:gpu"` — dans la quasi-totalité
des cas, c'est que le modèle chargé est un `.pt` et non le dossier
`*_openvino_model/`.

### Dépannage

| Symptôme | Cause probable |
|---|---|
| `clinfo -l` ne renvoie rien | `intel-opencl-icd` absent |
| `available_devices` → `['CPU']` seul | pilote absent, ou utilisateur hors du groupe `render` |
| Premier appel très lent (20–40 s) | compilation des kernels ; le cache OpenVINO la supprime aux runs suivants |
| Aucun gain face au CPU | modèle exporté en FP32 — réexporter avec `half=True` |
## Pistes d'amélioration

Classées par rapport entre l'effet obtenu et le travail à fournir. Chacune
indique ce qui est déjà en place, pour éviter de repartir de zéro à la reprise.

### 1. Temps inter-véhiculaire

`plan_tracks` contient la position métrique de chaque véhicule. L'écart entre
deux véhicules d'une même voie s'en déduit en mètres, puis en secondes une fois
divisé par la vitesse. En dessous de deux secondes, la distance de sécurité
n'est pas respectée : c'est une métrique de sécurité routière standard, qu'on ne
voit quasiment jamais dans une démonstration de détection.

Reste à faire : regrouper les véhicules par voie — la coordonnée latérale le
permet, la chaussée faisant 6 m —, trier par position longitudinale, calculer
les écarts successifs.

### 2. Détection d'incidents

Trois règles simples sur des données déjà disponibles : véhicule immobile sur
une voie (vitesse quasi nulle maintenue, déjà observé sur ce flux), circulation
à contresens (signe de la progression longitudinale opposé à celui de la zone),
congestion naissante (chute de la vitesse moyenne d'une zone). C'est ce qui fait
passer le projet du comptage à la supervision.

### 3. Mémoire des passages et tableau de bord

Tout est perdu à la fermeture. Enregistrer chaque passage — horodatage, zone,
classe, vitesse — dans une base SQLite ouvrirait les statistiques temporelles :
débit horaire, distribution des vitesses, part de poids lourds, comparaison
jour/nuit.

### 4. Lissage des vitesses

La vitesse est dérivée d'une différence de positions arrondies au mètre, ce qui
reste bruité : en simulation, un véhicule réellement à 110 km/h affiche un pic
médian d'environ 124 km/h. Un filtre de Kalman sur la position métrique, avec la
vitesse dans le vecteur d'état, remplacerait cette dérivation par une estimation
et donnerait des chiffres stables. C'est le préalable à toute lecture sérieuse
des vitesses affichées.

### 5. Configuration externalisée

Les huit tableaux de coordonnées des polygones, les longueurs réelles (75, 85 et
80 m), les limites de vitesse et l'URL du flux sont codés en dur : le projet ne
fonctionne que sur cette caméra. Un fichier de configuration, alimenté par un
petit outil de calibration — cliquer quatre points sur une image, saisir la
longueur réelle —, le rendrait utilisable sur n'importe quel flux.

### 6. Compléments rapides

- `sv.HeatMapAnnotator`, déjà importé et commenté, révélerait les voies
  réellement empruntées et les points de freinage.
- Enregistrer un clip de quelques secondes à chaque infraction détectée
  transformerait les compteurs en éléments consultables.

## Limites connues

- **Justesse des vitesses** : voir la piste 4 ci-dessus.
- **Une seule caméra** : voir la piste 5.
- **Aucun test automatisé.** La CI contrôle la cohérence de `uv.lock`, les
  erreurs de syntaxe et les noms indéfinis, mais ne vérifie aucun comportement.
  Elle n'installe pas les dépendances : l'environnement complet pèse 6,2 Go.
- **Lecture de plaques exclue.** La question revient naturellement : elle est
  tranchée par la résolution. L'homographie donne l'échelle exacte — une plaque
  française (520 mm) mesure **13 px de large au fond de la scène et 46 px au
  plus près de la caméra**, soit des caractères de 1,9 à 6,8 px de hauteur. Un
  OCR demande 16 px minimum, 20 à 25 px pour un taux de lecture correct : il
  manque un facteur trois dans le meilleur cas. Un agrandissement du véhicule le
  plus proche le confirme, la plaque n'y est qu'un rectangle clair. Il faudrait
  une caméra dédiée, cadrée serré sur une voie et bien plus définie.
- **Flux YouTube** : l'URL extraite du manifeste porte sa propre date de
  péremption (paramètre `expire`), six heures après son obtention. Au-delà, il
  faut relancer l'extraction — une session continue plus longue suppose de
  rafraîchir l'URL en cours de route.
