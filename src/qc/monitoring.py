"""J3 · Exploitation — dérive, baseline, métriques.

Ce module ne fait AUCUN affichage : il calcule, il renvoie. L'affichage est dans `qc.cli`.

Le J1 a activé la data capture, le J2 a mis l'application en service. Ce module répond à
la question qui reste : **est-ce que ce qui arrive aujourd'hui ressemble à ce sur quoi le
modèle a été validé ?**

    from qc import monitoring
    reference = monitoring.build_baseline()
    courant   = monitoring.read_capture()
    resultat  = monitoring.compare(reference, courant.frame)

Trois pièges tenus par ce module, chacun vérifié contre la bibliothèque installée :

  - Evidently 0.7 : les presets sont dans `evidently.presets`, et la clé du dictionnaire
    de résultat est `metric_name`. Tout le code trouvable en ligne cible la 0.4, où les
    presets étaient dans `evidently.metric_preset` (décision D18) ;
  - la data capture est du JSONL dont l'entrée est une CHAÎNE CSV, pas un objet. Il faut
    la redécouper ;
  - une comparaison n'a de sens qu'entre colonnes identiques. Reference et current
    doivent porter les mêmes noms, dans le même ordre.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from qc.config import DATA_DIR, config

#: Préfixes S3. Alignés sur `config.S3_PREFIXES` et sur le socle Terraform.
CAPTURE_PREFIX = "capture"
BASELINE_PREFIX = "baseline"
REPORTS_PREFIX = "reports"

#: Nom de la colonne de score, ajoutée aux mesures capteurs. La dérive du score est le
#: signal le plus lisible : elle bouge avant que les capteurs ne paraissent anormaux.
SCORE_COLUMN = "score"

#: Seuil de p-value au-delà duquel une colonne est considérée stable. Valeur par défaut
#: d'Evidently, conservée pour que le lab et la documentation en ligne concordent.
P_VALUE_SEUIL = 0.05

#: Part de colonnes dérivées au-delà de laquelle on parle de dérive du jeu entier.
PART_DERIVEE_SEUIL = 0.3


class MonitoringError(RuntimeError):
    """Erreur d'exploitation, formulée pour être lue par un apprenant."""


@dataclass(frozen=True)
class Capture:
    """Ce que l'endpoint a réellement vu et répondu."""

    frame: pd.DataFrame
    requetes: int

    @property
    def lignes(self) -> int:
        return len(self.frame)

    def summary(self) -> str:
        return (
            f"{self.lignes} prédictions capturées sur {self.requetes} requête(s)\n"
            f"  score moyen  {self.frame[SCORE_COLUMN].mean():.4f}\n"
            f"  score max    {self.frame[SCORE_COLUMN].max():.4f}"
        )


@dataclass(frozen=True)
class Drift:
    """Résultat d'une comparaison entre une référence et la production."""

    colonnes_derivees: int
    colonnes_totales: int
    part: float
    p_value_score: float
    rapport_html: Path
    details: dict[str, float] = field(default_factory=dict)

    @property
    def score_a_derive(self) -> bool:
        return self.p_value_score < P_VALUE_SEUIL

    @property
    def jeu_a_derive(self) -> bool:
        return self.part > PART_DERIVEE_SEUIL

    def summary(self) -> str:
        lignes = [
            f"{self.colonnes_derivees}/{self.colonnes_totales} colonnes dérivées"
            f" ({self.part:.0%})",
            f"  distribution des scores : p = {self.p_value_score:.4f}"
            f" — {'DÉRIVE' if self.score_a_derive else 'stable'}",
        ]
        if self.details:
            pires = sorted(self.details.items(), key=lambda kv: kv[1])[:5]
            lignes.append("  colonnes les plus dérivées :")
            lignes += [f"    {nom:<16} p = {p:.4f}" for nom, p in pires]
        lignes.append(f"  rapport : {self.rapport_html}")
        return "\n".join(lignes)


# ------------------------------------------------------------------- data capture


def _inference_time(objet: dict):
    """Horodatage de l'inférence d'un enregistrement de capture, ou None.

    C'est `eventMetadata.inferenceTime`, le moment où l'endpoint a RÉPONDU — pas le
    moment où le fichier de capture est apparu dans S3, qui arrive une à deux minutes
    plus tard. La distinction est ce qui permet d'écarter proprement les invocations de
    la construction de la baseline (voir `read_capture`).
    """
    from datetime import datetime

    brut = objet.get("eventMetadata", {}).get("inferenceTime", "")
    try:
        return datetime.fromisoformat(brut)
    except (TypeError, ValueError):
        return None


def _parse_capture(contenu: str, apres=None) -> tuple[list[list[float]], list[float], int]:
    """Découpe un fichier de capture JSONL. Renvoie (mesures, scores, requêtes retenues).

    Le format n'est pas celui qu'on attend. Chaque ligne du fichier est un objet JSON,
    mais `endpointInput.data` et `endpointOutput.data` sont des CHAÎNES : le CSV envoyé
    et les scores renvoyés, tels quels. Une requête portant vingt pièces produit donc UNE
    ligne de fichier contenant vingt lignes CSV et vingt scores séparés par des retours à
    la ligne — le même séparateur qu'au J1.

    `apres` écarte les enregistrements dont l'INFÉRENCE est antérieure à cette date. Un
    enregistrement sans horodatage lisible est conservé : mieux vaut une ligne de trop
    qu'une production silencieusement ignorée.
    """
    mesures: list[list[float]] = []
    scores: list[float] = []
    requetes = 0

    for ligne in contenu.splitlines():
        if not ligne.strip():
            continue
        try:
            objet = json.loads(ligne)
            enregistrement = objet["captureData"]
        except (json.JSONDecodeError, KeyError):
            continue

        if apres is not None:
            horodatage = _inference_time(objet)
            if horodatage is not None and horodatage <= apres:
                continue

        entree = enregistrement.get("endpointInput", {}).get("data", "")
        sortie = enregistrement.get("endpointOutput", {}).get("data", "")

        lignes_entree = [x for x in entree.replace("\r", "").split("\n") if x.strip()]
        valeurs_sortie = [
            x for x in sortie.replace(",", "\n").split("\n") if x.strip()
        ]

        # Une requête dont l'entrée et la sortie ne s'alignent pas est inexploitable :
        # on ne saurait pas quel score correspond à quelle pièce. On l'ignore plutôt que
        # de produire une comparaison fausse.
        if len(lignes_entree) != len(valeurs_sortie):
            continue

        retenues = 0
        for texte, score in zip(lignes_entree, valeurs_sortie):
            try:
                mesures.append([float(v) for v in texte.split(",")])
                scores.append(float(score))
                retenues += 1
            except ValueError:
                continue
        if retenues:
            requetes += 1

    return mesures, scores, requetes


def baseline_date():
    """Date de dépôt de la baseline, ou None si elle n'existe pas."""
    try:
        return config.client("s3").head_object(
            Bucket=config.s3_bucket, Key=f"{BASELINE_PREFIX}/baseline.csv"
        )["LastModified"]
    except Exception:  # noqa: BLE001
        return None


def read_capture(
    colonnes: list[str] | None = None, max_objets: int = 200, apres=None
) -> Capture:
    """Lit la data capture du groupe et la met en tableau.

    `colonnes` donne les noms des mesures. Sans elle, les colonnes sont numérotées, et la
    comparaison à la baseline échouera faute de noms communs.

    `apres` écarte les prédictions dont l'inférence est antérieure à cette date. C'est
    indispensable, et ce n'est pas évident : construire la baseline invoque l'endpoint
    sur les 392 lignes de test, et la data capture les enregistre comme n'importe quelle
    autre requête. Sans ce filtre, la référence se retrouve DANS la production qu'on lui
    compare, et la comparaison conclut invariablement à l'absence de dérive.

    Le filtre porte sur l'horodatage de CHAQUE enregistrement (`inferenceTime`), pas sur
    la date de dépôt du fichier : la capture s'écrit une à deux minutes après
    l'inférence, si bien que le fichier des invocations de la baseline atterrit APRÈS
    `baseline.csv`. Mesuré le 29/07/2026 avec un filtre par date de fichier : les 392
    lignes de la baseline comptées comme production, p = 1,0000 partout. Et le 28/07 :
    80 prédictions volontairement décalées, noyées dans ces 392 lignes, donnaient
    0 colonne dérivée sur 41.
    """
    s3 = config.client("s3")
    # La date du fichier reste un PRÉ-filtre valable dans un seul sens : un fichier
    # déposé avant `apres` ne peut pas contenir d'inférence postérieure. L'inverse est
    # faux, d'où le second filtre, par enregistrement, dans `_parse_capture`.
    objets = [
        o
        for o in s3.list_objects_v2(
            Bucket=config.s3_bucket, Prefix=f"{CAPTURE_PREFIX}/"
        ).get("Contents", [])
        if o["Size"] > 0 and (apres is None or o["LastModified"] > apres)
    ]

    if not objets and apres is None:
        raise MonitoringError(
            "Aucune donnée capturée dans capture/.\n"
            "  Deux causes : l'endpoint n'a jamais été invoqué, ou la data capture n'est\n"
            "  pas activée dans sa configuration — elle ne s'ajoute pas après coup.\n"
            "  Vérifier : `make check-day1`, contrôles 5 et 6."
        )

    objets.sort(key=lambda o: o["LastModified"], reverse=True)

    mesures: list[list[float]] = []
    scores: list[float] = []
    requetes = 0

    for objet in objets[:max_objets]:
        contenu = (
            s3.get_object(Bucket=config.s3_bucket, Key=objet["Key"])["Body"]
            .read()
            .decode("utf-8")
        )
        m, s, r = _parse_capture(contenu, apres=apres)
        mesures += m
        scores += s
        requetes += r

    if not mesures and apres is not None:
        raise MonitoringError(
            "Aucune prédiction capturée depuis la construction de la baseline.\n"
            "  La comparaison n'aurait porté que sur la baseline elle-même.\n"
            "  Corriger : invoquer l'endpoint, puis attendre une à deux minutes."
        )

    if not mesures:
        raise MonitoringError(
            f"{len(objets)} fichier(s) de capture lus, aucune prédiction exploitable.\n"
            "  Le format attendu est du JSONL avec captureData.endpointInput.data."
        )

    frame = pd.DataFrame(mesures, columns=colonnes[: len(mesures[0])] if colonnes else None)
    frame.columns = [str(c) for c in frame.columns]
    frame[SCORE_COLUMN] = scores

    return Capture(frame=frame, requetes=requetes)


# ----------------------------------------------------------------------- baseline


def build_baseline(source: Path | None = None) -> pd.DataFrame:
    """Construit la référence : le jeu de test, passé par l'endpoint.

    La référence n'est pas le jeu d'entraînement. Ce qu'on veut comparer, c'est ce que le
    modèle produisait sur des données qu'il n'avait pas vues, au moment où on l'a validé.
    Prendre le jeu d'entraînement donnerait une distribution de scores optimiste : même
    régularisée, la logistique choisit ses coefficients pour CES pièces-là, et son seuil
    F2 a été sélectionné sur des prédictions issues de ce même train.
    """
    from qc import inference

    source = source or DATA_DIR / "test.csv"
    if not source.is_file():
        raise MonitoringError(
            f"{source} est absent.\n  Corriger : `uv run qc load` d'abord."
        )

    brut = pd.read_csv(source, header=None)
    # Première colonne = cible, format du contrat d'entraînement (voir
    # secom.Split.write_csv). L'endpoint ne doit jamais la recevoir.
    mesures = brut.iloc[:, 1:]
    mesures.columns = [f"sensor_{i:03d}" for i in range(mesures.shape[1])]

    predictions = inference.predict(mesures.values.tolist())

    reference = mesures.copy()
    reference[SCORE_COLUMN] = [p.score for p in predictions]
    return reference


def save_baseline(reference: pd.DataFrame) -> str:
    """Dépose la référence dans S3 et renvoie son URI.

    Le versioning du bucket protège cette référence : comparer une production à une
    baseline suppose que la baseline n'a pas été remplacée entre-temps.
    """
    cle = f"{BASELINE_PREFIX}/baseline.csv"
    config.client("s3").put_object(
        Bucket=config.s3_bucket,
        Key=cle,
        Body=reference.to_csv(index=False).encode("utf-8"),
        ServerSideEncryption="AES256",
    )
    return f"s3://{config.s3_bucket}/{cle}"


def load_baseline() -> pd.DataFrame:
    """Relit la référence déposée dans S3."""
    import io

    try:
        corps = config.client("s3").get_object(
            Bucket=config.s3_bucket, Key=f"{BASELINE_PREFIX}/baseline.csv"
        )["Body"].read()
    except Exception as exc:  # noqa: BLE001
        raise MonitoringError(
            "Aucune baseline dans S3.\n  Corriger : `uv run qc drift` la construit."
        ) from exc
    return pd.read_csv(io.BytesIO(corps))


# -------------------------------------------------------------------------- dérive


def compare(reference: pd.DataFrame, courant: pd.DataFrame, sortie: Path | None = None) -> Drift:
    """Compare la production à la référence et écrit un rapport HTML.

    Les deux tableaux doivent porter LES MÊMES colonnes. Evidently ne compare que les
    colonnes communes et ignore les autres en silence : une comparaison portant sur zéro
    colonne commune renvoie « aucune dérive », ce qui ressemble à un succès.
    """
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    communes = [c for c in reference.columns if c in courant.columns]
    if len(communes) < 2:
        raise MonitoringError(
            "Référence et production n'ont pas de colonnes communes.\n"
            f"  référence : {list(reference.columns)[:4]}…\n"
            f"  production : {list(courant.columns)[:4]}…\n"
            "  Passer les noms de colonnes à `read_capture(colonnes=…)`."
        )

    definition = DataDefinition(numerical_columns=communes)
    rapport = Report([DataDriftPreset()])
    snapshot = rapport.run(
        reference_data=Dataset.from_pandas(reference[communes], data_definition=definition),
        current_data=Dataset.from_pandas(courant[communes], data_definition=definition),
    )

    sortie = sortie or DATA_DIR / "reports" / "drift.html"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(sortie))

    return _lire_resultat(snapshot.dict(), len(communes), sortie)


def _lire_resultat(resultat: dict, colonnes: int, rapport: Path) -> Drift:
    """Extrait les chiffres du dictionnaire produit par Evidently.

    La clé est `metric_name` en 0.7. Les exemples en ligne lisent `metric_id`, hérité de
    la 0.4 : la lecture renvoie alors None partout, et le rapport paraît vide alors qu'il
    est complet (décision D18).
    """
    derivees, part, p_score = 0, 0.0, 1.0
    details: dict[str, float] = {}

    for metrique in resultat.get("metrics", []):
        nom = metrique.get("metric_name", "")
        valeur = metrique.get("value")

        if nom.startswith("DriftedColumnsCount") and isinstance(valeur, dict):
            derivees = int(valeur.get("count", 0))
            part = float(valeur.get("share", 0.0))

        elif nom.startswith("ValueDrift(column=") and isinstance(valeur, (int, float)):
            colonne = nom.split("column=", 1)[1].split(",", 1)[0]
            details[colonne] = float(valeur)
            if colonne == SCORE_COLUMN:
                p_score = float(valeur)

    return Drift(
        colonnes_derivees=derivees,
        colonnes_totales=colonnes,
        part=part,
        p_value_score=p_score,
        rapport_html=rapport,
        details=details,
    )


def publish_report(rapport: Path) -> str:
    """Dépose le rapport HTML dans S3 et renvoie son URI."""
    cle = f"{REPORTS_PREFIX}/{rapport.name}"
    config.client("s3").put_object(
        Bucket=config.s3_bucket,
        Key=cle,
        Body=rapport.read_bytes(),
        ContentType="text/html",
        ServerSideEncryption="AES256",
    )
    return f"s3://{config.s3_bucket}/{cle}"


# ------------------------------------------------------------------------ MLflow


def log_to_mlflow(drift: Drift, capture: Capture) -> str:
    """Enregistre la comparaison dans MLflow. Renvoie l'identifiant de l'exécution.

    Une expérience par groupe, `qc-<TEAM_ID>`. L'intérêt du J3 n'est pas d'enregistrer une
    exécution mais de pouvoir en comparer plusieurs : c'est la courbe de la p-value sur
    trois exécutions qui montre la dérive, pas un chiffre isolé.
    """
    if not config.mlflow_tracking_uri:
        raise MonitoringError(
            "MLFLOW_TRACKING_URI est vide dans .env.\n"
            "  Le serveur est créé par le socle avec create_mlflow = true, puis\n"
            "  `make env-from-tf TEAM_ID=<groupe>`."
        )

    import mlflow

    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(f"qc-{config.team_id}")

    with mlflow.start_run() as execution:
        mlflow.log_params(
            {
                "endpoint": config.endpoint_name,
                "lignes_production": capture.lignes,
                "requetes": capture.requetes,
            }
        )
        mlflow.log_metrics(
            {
                "colonnes_derivees": drift.colonnes_derivees,
                "part_derivee": drift.part,
                "p_value_score": drift.p_value_score,
                "score_moyen": float(capture.frame[SCORE_COLUMN].mean()),
            }
        )
        if drift.rapport_html.is_file():
            mlflow.log_artifact(str(drift.rapport_html))
        return execution.info.run_id


# -------------------------------------------------------------------- CloudWatch


def endpoint_metrics(minutes: int = 60) -> dict[str, float]:
    """Métriques de l'endpoint sur la dernière heure.

    `ModelLatency` est en MICROsecondes. C'est la source d'erreur classique : lue en
    millisecondes, une latence de 400 ms paraît être de 400 000 ms, et on croit à un
    incident.
    """
    from datetime import datetime, timedelta, timezone

    fin = datetime.now(timezone.utc)
    debut = fin - timedelta(minutes=minutes)
    dimensions = [
        {"Name": "EndpointName", "Value": config.endpoint_name},
        {"Name": "VariantName", "Value": "AllTraffic"},
    ]

    requetes = [
        ("invocations", "Invocations", "Sum"),
        ("erreurs_4xx", "Invocation4XXErrors", "Sum"),
        ("erreurs_5xx", "Invocation5XXErrors", "Sum"),
        ("latence_us", "ModelLatency", "Average"),
    ]

    reponse = config.client("cloudwatch").get_metric_data(
        MetricDataQueries=[
            {
                "Id": identifiant,
                "MetricStat": {
                    "Metric": {
                        "Namespace": "AWS/SageMaker",
                        "MetricName": metrique,
                        "Dimensions": dimensions,
                    },
                    "Period": 300,
                    "Stat": statistique,
                },
            }
            for identifiant, metrique, statistique in requetes
        ],
        StartTime=debut,
        EndTime=fin,
    )

    return {
        serie["Id"]: float(sum(serie["Values"]) / len(serie["Values"]))
        if serie["Values"] and serie["Id"] == "latence_us"
        else float(sum(serie["Values"]))
        for serie in reponse["MetricDataResults"]
    }


def alarm_states() -> dict[str, str]:
    """État des alarmes du groupe. `ALARM`, `OK` ou `INSUFFICIENT_DATA`.

    `INSUFFICIENT_DATA` n'est pas une panne : une alarme sans données récentes est dans
    cet état, ce qui est normal sur un endpoint qu'on vient d'allumer.
    """
    alarmes = config.client("cloudwatch").describe_alarms(
        AlarmNamePrefix=f"qc-{config.team_id}-"
    )["MetricAlarms"]
    return {a["AlarmName"]: a["StateValue"] for a in alarmes}


def websocket_handshake_status(
    hote: str, chemin: str, origine: str, port: int = 80, timeout: float = 10.0
) -> int:
    """Code HTTP du handshake websocket, avec un VRAI en-tête Origin. 0 si injoignable.

    La leçon du J3 §6.1 : un `curl` sans Origin obtient 101 même quand tout navigateur
    réel reçoit 403 — Streamlit ne vérifie l'origine que si elle est fournie. Ce
    handshake envoie donc l'Origin qu'enverrait un navigateur pointé sur l'ALB, et c'est
    le seul contrôle scriptable qui exerce le chemin websocket comme un utilisateur.

    101 : l'application accepte le navigateur. 403 : protection XSRF/CORS mal
    configurée — vérifier STREAMLIT_BROWSER_SERVER_ADDRESS dans la définition de tâche.
    """
    import http.client

    connexion = http.client.HTTPConnection(hote, port, timeout=timeout)
    try:
        connexion.putrequest("GET", chemin, skip_accept_encoding=True)
        connexion.putheader("Connection", "Upgrade")
        connexion.putheader("Upgrade", "websocket")
        connexion.putheader("Sec-WebSocket-Version", "13")
        connexion.putheader("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")
        connexion.putheader("Origin", origine)
        connexion.endheaders()
        return connexion.getresponse().status
    except OSError:
        return 0
    finally:
        connexion.close()
