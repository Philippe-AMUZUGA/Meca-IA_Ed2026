"""Utilitaires communs aux générateurs de jeux simulés : écriture du classeur et de la fiche.

Les scripts gen_<nom>.py importent ce module : le classeur et la fiche sortent ainsi toujours
au même format, avec des dates fixes (même empreinte à chaque exécution, à versions égales).
"""
import hashlib, io, re, zipfile


def ecrire_xlsx(tableau, chemin):
    """Écrit le classeur avec auteur, titre et dates fixes : même empreinte md5 à chaque exécution."""
    import pandas as pd
    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as classeur:
        tableau.to_excel(classeur, index=False)
        p = classeur.book.properties
        p.creator, p.lastModifiedBy, p.title = "Meca-IA", "Meca-IA", chemin.stem
    with zipfile.ZipFile(tampon) as zin, zipfile.ZipFile(chemin, "w", zipfile.ZIP_DEFLATED) as zout:
        for nom in zin.namelist():
            contenu = zin.read(nom)
            if nom == "docProps/core.xml":  # dates de création et de modification fixées
                contenu = re.sub(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", b"2026-10-01T00:00:00Z", contenu)
            zout.writestr(zipfile.ZipInfo(nom, date_time=(2026, 10, 1, 0, 0, 0)), contenu, zipfile.ZIP_DEFLATED)


def ecrire_jeu(tableau, dossier, nom):
    """Écrit MecaIA-<nom>.xlsx dans le dossier et rend (chemin, octets)."""
    dossier.mkdir(exist_ok=True)
    chemin = dossier / f"MecaIA-{nom}.xlsx"
    ecrire_xlsx(tableau, chemin)
    return chemin, chemin.read_bytes()


APERCU_PROPRE = {"Laminoir", "Laminoir_Premier_Ordre"}   # jeux dont le générateur ajoute lui-même un aperçu transposé


def apercu(tableau, colonnes, n=6, largeur=9):
    """Tableau Markdown de n lignes réelles (les premières) avec une ligne d'unités ; colonnes abrégées au-delà de `largeur`."""
    unites = {}
    for c, u, _ in colonnes:
        m = re.fullmatch(r"(\D+)(\d+) à \1(\d+)", c)
        for x in (range(int(m.group(2)), int(m.group(3)) + 1) if m else [None]):
            unites[f"{m.group(1)}{x:0{len(m.group(2))}d}" if m else c] = u
    noms = list(tableau.columns)
    gardes = noms if len(noms) <= largeur else noms[:5] + [None] + noms[-3:]

    def cellule(v):
        if isinstance(v, float):
            return "vide" if v != v else f"{v:g}"
        return str(v)

    def ligne(valeurs):
        return "| " + " | ".join(valeurs) + " |"

    corps = [ligne(["…" if c is None else cellule(r[c]) for c in gardes]) for _, r in tableau.head(n).iterrows()]
    entete = [ligne(["…" if c is None else f"`{c}`" for c in gardes]), ligne(["---"] * len(gardes)),
              ligne(["" if c is None else f"*{unites.get(c, '')}*" for c in gardes])]
    return "\n".join(entete + corps)


def ecrire_fiche(dossier, nom, tableau, octets, cible, type_probleme, origine, ligne, colonnes, verite, avec_apercu=None):
    """Écrit MecaIA-<nom>.md au gabarit des jeux du dépôt.

    colonnes : liste de (nom, unité, description) ; verite : paragraphe « Vérité connue ».
    avec_apercu : aperçu de 6 lignes réelles avec unités ; présent par défaut, sauf pour les jeux de APERCU_PROPRE dont le
    générateur écrit son propre aperçu après la fiche (laminoir) ; True le force, False le retire.
    Ni date, ni durée, ni score : le score de référence n'a qu'une source, le corrigé.
    """
    if avec_apercu is None:
        avec_apercu = nom not in APERCU_PROPRE
    bloc = (f"Aperçu : {min(6, len(tableau))} lignes réelles du fichier, avec l'unité de chaque colonne"
            f"{' (colonnes abrégées)' if tableau.shape[1] > 9 else ''}.\n\n{apercu(tableau, colonnes)}\n\n") if avec_apercu else ""
    manquants = ", ".join(f"`{c}` : {n}" for c, n in tableau.isna().sum().items() if n > 0) or "aucune"
    lignes_col = "\n".join(f"| `{c}` | {u} | {d} |" for c, u, d in colonnes)
    fiche = f"""# MecaIA-{nom}.xlsx

| Champ | Valeur |
|---|---|
| fichier | `MecaIA-{nom}.xlsx`, une seule feuille |
| sha256 | `{hashlib.sha256(octets).hexdigest()}` |
| octets | {len(octets)} |
| lignes, colonnes | {tableau.shape[0]}, {tableau.shape[1]} |
| cible | {cible} |
| type_probleme | {type_probleme} |
| origine_publique | {origine} |
| licence_origine | CC BY 4.0 |
| transformation | simulé |
| valeurs manquantes | {manquants} |

{ligne}

| Colonne | Unité | Description |
|---|---|---|
{lignes_col}

{bloc}{verite}
"""
    (dossier / f"MecaIA-{nom}.md").write_text(fiche, encoding="utf-8")
