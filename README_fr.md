# Mountain Matsumoto Geodesics

Ce projet sert à visualiser des géodésiques induites par des métriques de Matsumoto uniformes sur des maillages de montagnes réalistes, puis à les comparer aux plus courts chemins euclidiens.

## Contexte

Une métrique de Matsumoto est une métrique de Finsler, c'est-à-dire une extension possiblement asymétrique des métriques riemanniennes. Avec un vecteur `omega` uniforme orienté vers le haut, elle peut s'interpréter comme un coût ou un temps de déplacement le long d'une pente sous l'effet de la gravité.

La théorie prédit que les chemins optimaux selon Matsumoto ont tendance à privilégier des pentes douces et régulières, quitte à faire de petits détours par rapport au chemin le plus court au sens euclidien.

La métrique de Randers, qui est la métrique de Finsler la plus courante, n'a pas ces propriétés lorsqu'elle est uniforme : ses géodésiques coïncident alors avec celles de la métrique riemannienne associée.

`finsler_gaussian_bump_demo.py` était une première tentative de visualiser cette différence, mais le projet vise maintenant à utiliser des maillages plus réalistes.

## Pipeline

Les scripts affichent en 3D, via `trimesh`, le maillage choisi ainsi que les chemins géodésiques optimaux entre des points.

Le graphe utilisé pour déterminer les chemins géodésiques, via l'algorithme de Dijkstra, n'est pas le graphe du maillage d'origine. Celui-ci est trop régulier et crée des artefacts. On utilise donc une version à 3 sauts de ce graphe. Cela peut parfois créer des raccourcis non désirés à travers le maillage, mais permet d'obtenir des trajectoires plus lisses. L'idéal serait un algorithme de type fast marching, mais il faudrait en développer une version compatible avec la métrique de Matsumoto.

Trois types de chemins peuvent être tracés :

- le chemin optimal selon Matsumoto dans le sens de la montée ;
- le chemin optimal selon Matsumoto dans le sens de la descente ;
- le chemin optimal au sens euclidien, qui ne dépend pas du sens.

Chacun de ces affichages peut être activé ou désactivé dans les scripts.

## Fichiers principaux

`paths_core.py` est le fichier utilitaire principal. Il regroupe les fonctions communes et les paramètres globaux réglables, notamment :

- le fichier STL utilisé ;
- le style d'affichage du maillage ;
- les couleurs des chemins ;
- la construction du graphe ;
- les métriques et les calculs de plus courts chemins.

`random_paths.py` et `summit_paths.py` servent surtout à explorer le maillage pour trouver des paires de points intéressantes.

`random_paths.py` choisit plusieurs points entièrement au hasard, puis trace les chemins pour toutes les paires.

`summit_paths.py` prend le point le plus haut du maillage, choisit aléatoirement quelques points dans une zone basse du maillage, que l'on appelle ici des bases, puis trace les chemins entre le sommet et ces bases. Il ne trace pas les chemins entre les bases.

`pair_paths.py` sert ensuite à visualiser plus précisément les chemins entre deux points choisis manuellement. Il faut y renseigner les identifiants des deux sommets voulus.

L'option `SHOW_POINT_LABELS` permet d'identifier les points dans la visualisation. Les identifiants des points sont aussi affichés dans les logs, ce qui permet de les reporter ensuite dans `pair_paths.py`.

La distinction entre chemin montant et chemin descendant est faite automatiquement dans les trois scripts : pour chaque paire de points, le point le plus haut est identifié à partir de son altitude.

## Données

Les fichiers de données sont rangés dans le dossier `Data/`.

Le projet contient actuellement deux maillages :

- `Mount Fuji.stl` ;
- `Neouvielle.stl`.

Pour le mont Fuji, on dispose aussi d'une texture satellite qui peut être appliquée au maillage au lieu de le colorier par altitude. La même logique pourra être étendue à d'autres maillages si l'on dispose de textures compatibles.
