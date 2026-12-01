# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""Construit les classeurs MecaIA-Resistance_Traction_Composite.xlsx et MecaIA-Resistance_Composite.xlsx
à partir du jeu public California Housing.

Le dépôt ne distribue pas ces classeurs : le jeu d'origine est diffusé avec la bibliothèque scikit-learn (Pace et Barry,
1997, Sparse Spatial Autoregressions, Statistics and Probability Letters 33, pp. 291-297 ; données du recensement
californien de 1990, 20 640 districts, depuis StatLib), et sa licence n'est pas précisée par la source. Ce script
télécharge le jeu par `sklearn.datasets.fetch_california_housing`, puis applique les transformations ci-dessous pour
obtenir les classeurs des notebooks E18-1 (20 640 lignes) et E05-2 (2 000 lignes). Le script est publié sous licence
MIT ; les données téléchargées restent soumises aux droits de leurs détenteurs. Citez toujours la source d'origine
avec le jeu.

Transformations. Les huit variables des districts sont réinterprétées en réglages de stratification d'un composite,
par des relations affines : le revenu médian devient le ratio fibres sur matrice (inchangé), l'âge médian des
logements la température de cuisson (10 fois l'âge, plus 100), le nombre moyen de pièces la pression de compactage
(0,5 fois, plus 0,5), le nombre moyen de chambres la durée de polymérisation (10 fois, plus 30), la population
l'humidité de la résine (0,01 fois, plus 0,2), l'occupation moyenne la densité des fibres (inchangée), la latitude la
vitesse de refroidissement (inchangée) et la longitude, décalée de 125 pour devenir positive, le taux d'additifs,
arrondi à deux décimales. La valeur médiane des logements devient la résistance à la traction en MPa : 100 fois la
valeur, plus 200. La valeur d'origine est plafonnée à 5,00001 par la source, d'où une résistance maximale de 700 MPa
(à un millième près) : c'est l'écrêtage cité dans les notebooks.

Resistance_Traction_Composite garde les 20 640 districts dans l'ordre de la source. Resistance_Composite en retient
2 000, dans l'ordre fixé par la liste POSITIONS_ECHANTILLON ci-dessous (positions comptées à partir de 0 dans le
tableau de la source), puis arrondit chaque colonne : ratio et densité à 3 décimales, pression, durée, humidité,
vitesse et taux d'additifs à 2 décimales, résistance à 1 décimale, température à l'unité. La liste a été relevée sur
le classeur du notebook E05-2 : elle fige l'échantillon, dont le tirage d'origine n'est pas conservé.

Usage, depuis la racine du dépôt :

    python generateurs/construire_resistance_composite.py                  # écrit les deux classeurs dans donnees/
    python generateurs/construire_resistance_composite.py mon_dossier
    python generateurs/construire_resistance_composite.py --jeu Resistance_Composite

Le script contrôle les valeurs clés des classeurs (dimensions, somme de la cible de la source, moyenne et extrêmes de
la résistance) avant de les écrire. Sans connexion et sans copie locale de la source, il s'arrête avec un message
clair et n'écrit rien. Bibliothèques : numpy, pandas, scikit-learn, openpyxl.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing

JEUX = {
    "Resistance_Traction_Composite": "MecaIA-Resistance_Traction_Composite.xlsx",
    "Resistance_Composite": "MecaIA-Resistance_Composite.xlsx",
}

# Positions des 2 000 districts de l'échantillon dans le tableau de la source (à partir de 0).
POSITIONS_ECHANTILLON = (
    15102, 11062, 19475, 16657, 1653, 19344, 11933, 10645, 15702, 12584, 15580, 16214, 9334, 7154, 20344,
    17889, 15813, 4397, 2147, 3754, 15605, 17544, 2701, 19053, 2648, 3950, 9983, 15028, 11695, 17688, 20577,
    11389, 6665, 11368, 4204, 12066, 12764, 13693, 18053, 9339, 18423, 7513, 9673, 8385, 5155, 16984, 12689,
    3273, 5358, 20490, 9527, 14702, 20543, 3800, 5315, 19129, 1457, 10554, 19088, 4108, 5658, 17857, 3663,
    15299, 11412, 11267, 10816, 18071, 4432, 16454, 20006, 18303, 3964, 4683, 13484, 11394, 18753, 5682,
    10610, 7711, 18934, 15807, 5970, 10253, 4874, 6353, 20306, 8050, 9618, 6468, 3654, 1640, 12474, 10716,
    7881, 15180, 10355, 4239, 8239, 9599, 18723, 8937, 1754, 7958, 14789, 16772, 9320, 2102, 11288, 12590,
    14113, 19545, 17624, 2407, 9745, 3152, 6218, 2814, 347, 15380, 13063, 5402, 2933, 16627, 12083, 17907,
    10396, 8909, 14106, 8719, 2380, 16582, 9152, 13292, 15891, 14954, 15186, 415, 12437, 6851, 12640, 18573,
    7524, 8773, 12712, 14456, 14724, 18571, 2476, 5449, 1593, 9617, 6939, 12026, 9824, 14752, 6084, 13402,
    10978, 20211, 13478, 4160, 3457, 13814, 7682, 11404, 13820, 16604, 16607, 19505, 4023, 12285, 16715,
    20586, 11817, 19422, 15542, 2612, 20389, 7070, 3886, 6736, 16908, 837, 8931, 2076, 2289, 11422, 18251,
    4146, 19041, 1140, 17604, 13145, 11214, 8276, 5591, 10293, 12692, 7848, 17054, 10143, 357, 17555, 7872,
    2403, 16724, 8954, 18277, 17189, 19465, 11596, 7150, 14162, 4899, 2199, 6454, 391, 12173, 327, 18275,
    18411, 15406, 14266, 12236, 16326, 5916, 20268, 20158, 510, 8505, 12658, 10476, 1648, 11146, 8380, 9854,
    7802, 7739, 11454, 14615, 8742, 444, 995, 11623, 17859, 4345, 9733, 7235, 10469, 16792, 1494, 18009,
    10672, 13610, 7232, 5405, 4138, 14197, 17558, 2256, 10258, 2716, 11611, 16281, 9198, 10073, 18921, 7359,
    16425, 8303, 2271, 17562, 1440, 14440, 17133, 4649, 6244, 118, 15453, 20130, 20014, 13812, 19329, 12288,
    7438, 1736, 16111, 15713, 19588, 18961, 17505, 18041, 7083, 986, 15268, 975, 1481, 8117, 5427, 8561,
    15750, 12097, 9870, 3918, 11198, 13654, 14728, 9735, 9569, 4575, 14866, 4088, 20627, 11375, 8111, 4996,
    13257, 18450, 3449, 18429, 19494, 16596, 4087, 19226, 3430, 5734, 4210, 5561, 5737, 11203, 8354, 11631,
    9695, 11482, 9179, 5600, 221, 16068, 4796, 20540, 19695, 457, 18588, 16925, 19153, 18080, 19105, 8975,
    16121, 5847, 6211, 18633, 8865, 2884, 3898, 812, 15692, 14791, 331, 2888, 3000, 11774, 318, 6643, 19278,
    8428, 14968, 9332, 14462, 3460, 19716, 2677, 14432, 5512, 8179, 19217, 9686, 2223, 18291, 20206, 14257,
    5361, 11526, 2383, 13453, 951, 12785, 4943, 17668, 10411, 1310, 7225, 13504, 7686, 14494, 14172, 8957,
    10435, 3966, 19871, 7930, 16196, 2382, 13042, 2347, 3151, 3389, 3031, 14741, 11802, 13565, 4799, 16376,
    19366, 7350, 15312, 18634, 6139, 11116, 8069, 12717, 6118, 2215, 9333, 6687, 18039, 4692, 4784, 6445,
    1548, 7798, 16123, 16811, 9740, 15546, 7860, 6753, 10933, 3632, 11040, 727, 7338, 12543, 4235, 14063,
    20144, 12416, 18178, 14091, 16443, 10607, 9302, 6865, 491, 3259, 13429, 18539, 5563, 17444, 12489, 5152,
    12768, 19641, 9307, 7610, 3760, 8089, 14458, 2329, 5858, 18366, 20030, 2668, 12851, 4925, 13803, 10657,
    10729, 11595, 18587, 19590, 10582, 8672, 3130, 2539, 12914, 7299, 17501, 8261, 5555, 18321, 17192,
    12321, 7905, 14402, 7801, 4877, 5942, 868, 14780, 9392, 11041, 16474, 15719, 5790, 2359, 16845, 3472,
    6876, 15230, 19019, 8867, 13226, 18994, 1174, 1527, 4963, 13566, 1113, 11154, 10138, 10742, 11944, 8184,
    430, 3710, 6788, 14782, 8159, 19205, 15664, 2400, 8764, 6398, 15295, 9132, 12234, 10142, 9794, 17793,
    2653, 4770, 14218, 6982, 11884, 7667, 9645, 8041, 6259, 8415, 19734, 12408, 3693, 9816, 19634, 8591,
    16836, 10222, 19098, 13254, 17220, 17361, 2480, 5394, 11323, 8594, 18927, 8157, 11733, 9109, 13194,
    17609, 6220, 5017, 3381, 18830, 19711, 3645, 5863, 4132, 15338, 15402, 2314, 19804, 2535, 10637, 7159,
    16972, 224, 6526, 17672, 18799, 213, 18771, 506, 18110, 12662, 8841, 183, 18910, 14695, 17727, 15169,
    16250, 7595, 473, 59, 9178, 19496, 20068, 1621, 4412, 12754, 16826, 2211, 3476, 14272, 9638, 8038,
    12829, 1209, 9583, 8747, 20529, 8011, 8088, 7561, 1783, 8083, 15643, 18119, 5221, 7277, 4508, 13657,
    13335, 8992, 9251, 203, 10821, 6426, 6000, 12784, 3572, 15858, 19581, 14399, 5382, 18378, 16246, 20191,
    19872, 15331, 3577, 15503, 15241, 2894, 4361, 8806, 3054, 19530, 3126, 747, 7706, 3083, 12677, 14117,
    11542, 20201, 2902, 18068, 16313, 4804, 5055, 4372, 17124, 5717, 10683, 3641, 3596, 3175, 2167, 8347,
    9739, 11609, 14517, 13296, 15252, 7737, 4722, 10338, 3407, 2317, 16252, 15259, 18870, 4926, 16201,
    20391, 1375, 5777, 2108, 10171, 2945, 12789, 17186, 2232, 9864, 13997, 17396, 2819, 12286, 10590, 7538,
    15143, 19094, 3485, 1320, 9898, 9098, 9232, 6765, 14796, 16166, 7508, 2474, 1335, 5159, 2979, 7780,
    17451, 2125, 17756, 15649, 16108, 8012, 19896, 17398, 9486, 9743, 9443, 10376, 2721, 12755, 14616, 7475,
    13590, 14400, 20453, 7162, 20480, 9964, 15829, 16319, 8413, 15097, 14041, 16790, 15558, 14142, 8452,
    10609, 7072, 4283, 1491, 7722, 7408, 13281, 90, 9057, 17766, 18312, 4360, 5889, 9104, 4332, 15477, 9742,
    2227, 15153, 8266, 18908, 15120, 4421, 14058, 5912, 2998, 9906, 14503, 8757, 8258, 4783, 9879, 14229,
    18621, 4264, 4895, 12880, 10191, 10030, 2609, 4327, 943, 1328, 20516, 17753, 4658, 12216, 17042, 20612,
    6934, 9659, 7908, 3735, 8511, 3814, 260, 4788, 1851, 4621, 16016, 20172, 16398, 1987, 1057, 15565, 4282,
    9263, 13987, 1674, 6002, 17231, 7155, 8881, 11649, 3423, 2502, 17692, 352, 18996, 19302, 3684, 4368,
    10072, 12737, 15404, 20614, 2900, 6085, 11440, 5234, 20562, 4906, 12449, 15755, 10112, 14397, 1384,
    8444, 11388, 18863, 7680, 6705, 10438, 14711, 9533, 12517, 5373, 8406, 15935, 2841, 10571, 4393, 13342,
    106, 10561, 13543, 12736, 130, 1859, 1050, 14952, 13341, 11619, 14319, 3638, 4009, 17147, 122, 12696,
    16122, 9047, 3255, 1550, 17139, 2303, 9650, 5256, 3591, 9643, 17538, 14228, 19606, 19417, 7398, 1560,
    12247, 10974, 1118, 1574, 6037, 10194, 8746, 12962, 18229, 10956, 8583, 57, 8596, 5869, 6805, 19885,
    13044, 2638, 19571, 7379, 18451, 10532, 3697, 2976, 7719, 8553, 16619, 6044, 5752, 16486, 5265, 2259,
    5573, 9102, 7681, 8080, 11541, 6907, 15749, 9977, 9582, 6447, 14721, 1941, 16856, 12167, 3736, 6446,
    16633, 9883, 385, 13365, 892, 1565, 10724, 17560, 6553, 16750, 12042, 7657, 13070, 1077, 18586, 9143,
    4251, 4089, 8271, 9928, 6342, 13824, 17515, 4277, 12190, 13055, 15798, 7991, 17858, 926, 16935, 9065,
    12864, 18109, 19820, 8830, 8421, 1646, 1110, 19988, 4198, 3438, 19280, 4994, 6261, 6417, 13068, 8357,
    10511, 12910, 13881, 13493, 10395, 9299, 8590, 17627, 10440, 6492, 14088, 5520, 254, 19967, 15909,
    11463, 1573, 6154, 7193, 8549, 14445, 14077, 18846, 18025, 18437, 18440, 10130, 13648, 12278, 16404,
    4738, 7276, 12148, 8395, 2913, 10446, 9173, 15053, 8132, 2090, 18030, 8816, 4684, 10000, 12799, 3, 9969,
    12877, 14040, 8802, 13185, 19662, 14892, 350, 12888, 14268, 16875, 20152, 19994, 3650, 17603, 2871, 42,
    11685, 2924, 804, 2815, 14407, 5837, 18035, 16923, 12003, 9197, 2831, 6569, 8291, 46, 20462, 17461,
    14992, 7933, 15618, 12690, 12746, 19466, 9688, 11171, 4093, 10192, 14823, 14291, 17415, 18175, 18607,
    7573, 15382, 2281, 4702, 9882, 15855, 3867, 10921, 13910, 14492, 6612, 18638, 15978, 19024, 15359, 5896,
    6303, 11428, 6803, 8368, 5523, 9079, 2332, 2847, 18981, 18096, 4295, 19040, 11034, 717, 17373, 15356,
    16446, 696, 16399, 3096, 2116, 15184, 4471, 18744, 7666, 11246, 17854, 13599, 8130, 17601, 4521, 8329,
    13032, 7704, 14978, 8300, 2201, 3319, 13773, 3006, 4613, 17916, 14348, 16021, 17526, 9893, 11190, 15508,
    14249, 3872, 14320, 4942, 13282, 5420, 13255, 2605, 16783, 13162, 10860, 5625, 15659, 11308, 6078,
    11778, 13585, 5198, 18260, 18581, 8780, 14176, 14107, 1531, 13598, 13896, 17597, 5665, 1189, 16278,
    10630, 20313, 20298, 8140, 9793, 15971, 12185, 15317, 14226, 8016, 7017, 17613, 8895, 2349, 3744, 12101,
    13056, 9382, 15886, 6508, 8599, 10919, 12156, 571, 13458, 11559, 2060, 8412, 6538, 7184, 835, 5933,
    10027, 15966, 6963, 7661, 294, 13269, 14259, 6886, 9760, 6602, 16995, 4827, 9377, 7220, 20050, 15397,
    5597, 14286, 5481, 3179, 5303, 13117, 19187, 5153, 10273, 6321, 20469, 11520, 10533, 3426, 10298, 13829,
    8565, 10589, 6161, 4010, 7120, 5399, 15381, 17593, 16766, 1393, 10382, 4195, 2571, 1180, 13017, 2949,
    16841, 17363, 3847, 6576, 5633, 6444, 7804, 7091, 17391, 2984, 13516, 6453, 2166, 8535, 20281, 8051,
    862, 474, 13621, 17014, 18383, 16054, 1388, 13502, 745, 18211, 15615, 17255, 9588, 9314, 456, 11112,
    10507, 17856, 8660, 10492, 16334, 18265, 2222, 12330, 1812, 1171, 18523, 9517, 7535, 15684, 14575,
    10738, 10038, 13995, 41, 3191, 11958, 9997, 10514, 4589, 13337, 16207, 1150, 1983, 2877, 4720, 17529,
    6276, 8146, 16805, 19130, 13220, 14469, 7511, 7750, 20084, 3497, 4868, 35, 8640, 14681, 14663, 15764,
    5201, 4460, 9779, 15965, 7941, 629, 9706, 14863, 328, 1666, 4982, 17774, 17434, 12581, 9169, 1265,
    18478, 7688, 16065, 20165, 2683, 4513, 17459, 17671, 2915, 7255, 17881, 13872, 6904, 18299, 20118, 8108,
    14658, 1900, 4452, 8477, 6424, 11160, 17340, 5570, 1299, 3101, 2722, 2193, 9846, 2422, 2390, 2063,
    12886, 18528, 4018, 17300, 20340, 8019, 5049, 1748, 4216, 20051, 17967, 9304, 4863, 17867, 12532, 6745,
    19399, 17261, 18861, 429, 10588, 10024, 18316, 10995, 14366, 3051, 17637, 18975, 15101, 13984, 18021,
    31, 10530, 10307, 17875, 7794, 14157, 15306, 13170, 8229, 16722, 17099, 1569, 7223, 1359, 14754, 2860,
    2931, 2916, 9118, 19952, 2496, 15410, 16496, 13926, 10285, 10060, 1467, 220, 15672, 12175, 268, 1434,
    4866, 17351, 3961, 18567, 6681, 3724, 12146, 8827, 10010, 3344, 13178, 6033, 19192, 13107, 14410, 10108,
    3116, 7078, 6592, 5669, 2123, 14310, 11658, 5639, 20287, 10388, 12878, 5457, 15137, 3392, 393, 8099,
    7326, 9961, 16379, 1058, 6046, 8925, 6351, 9253, 11621, 2792, 8109, 4191, 1190, 15416, 16887, 18496,
    7743, 14917, 3622, 9493, 16546, 16436, 16703, 19488, 10040, 15486, 18236, 11427, 9212, 16844, 17475, 17,
    8581, 4991, 1366, 1482, 7113, 18376, 714, 282, 19919, 9972, 11063, 17041, 13122, 277, 3515, 8899, 520,
    4714, 14139, 18804, 17494, 3904, 5319, 3366, 13800, 19625, 8246, 6591, 8356, 17484, 10701, 14294, 4145,
    8295, 8875, 6436, 1465, 19103, 8999, 4634, 16905, 5357, 5246, 10762, 9851, 10402, 17345, 3514, 12070,
    10057, 17948, 12996, 18058, 11166, 15315, 19761, 18087, 9952, 6419, 6237, 3583, 16560, 4386, 5705,
    13695, 20638, 13681, 5156, 7502, 19935, 483, 6835, 2594, 12852, 11899, 7313, 13678, 11138, 11545, 16877,
    8627, 8191, 2361, 8913, 12229, 14358, 6094, 4913, 3690, 9845, 4225, 985, 9767, 13293, 5129, 16918, 5370,
    15428, 9095, 14797, 17009, 6467, 5011, 5447, 11320, 18904, 10638, 12015, 9621, 10973, 11213, 4694,
    11558, 12081, 12269, 2704, 3503, 742, 15704, 1791, 17495, 20609, 2493, 13559, 1993, 14287, 7849, 10103,
    4946, 2352, 12945, 13454, 3244, 10367, 15901, 17211, 18770, 18864, 15540, 10796, 16694, 5648, 5525,
    8429, 18986, 2307, 5465, 15517, 11606, 17798, 15581, 19170, 6873, 3890, 12905, 12438, 18398, 6254,
    17224, 14924, 4114, 19749, 12939, 2209, 9902, 4201, 14487, 2296, 7406, 4286, 936, 1112, 12937, 17428,
    7283, 992, 19818, 11290, 8502, 659, 12610, 12245, 1400, 3128, 9186, 4610, 12252, 3750, 9658, 2642, 5180,
    6551, 6669, 1326, 15770, 8633, 13862, 6588, 10297, 6425, 7134, 12853, 3646, 20021, 6871, 17191, 332,
    15718, 20246, 15036, 9224, 19030, 7315, 10989, 19774, 19498, 3171, 17380, 1421, 9755, 9042, 6186, 18343,
    8274, 9872, 6608, 1756, 9849, 2413, 16248, 15840, 16002, 14812, 15130, 10196, 18474, 172, 15253, 9142,
    15461, 16479, 11367, 15008, 16205, 6106, 4014, 5925, 3199, 15522, 8346, 14457, 3401, 15563, 15942, 9080,
    4061, 4841, 14372, 7457, 7014, 20286, 2790, 11313, 13062, 7708, 16883, 13322, 19721, 8006, 17522, 10347,
    16524, 11886, 18077, 14161, 18076, 8037, 6929, 9150, 4012, 4458, 10809, 2817, 9096, 2727, 11339, 4701,
    3416, 15781, 1435, 8851, 8838, 14016, 1027, 15224, 12364, 11258, 17114, 18620, 11978, 2277, 3743, 12462,
    1774, 16894, 8836, 3429, 15958, 7870, 17119, 14256, 6049, 12426, 16976, 17172, 453, 10613, 10777, 17969,
    18909, 20410, 13018, 8336, 15033, 11551, 17031, 2194, 6047, 10123, 8572, 11387, 18773, 5693, 7076,
    12555, 11235, 5206, 5174, 12293, 8907, 13287, 14246, 16367, 5560, 19039, 20078, 19113, 14314, 14349,
    3139, 14619, 15993, 6381, 20593, 9400, 17012, 7331, 7825, 2044, 16838, 4618, 14540, 12805, 8568, 16583,
    10407, 2627, 2586, 20531, 18826, 17911, 6, 6260, 703, 2829, 12387, 1385, 12523, 8654, 250, 7771, 12941,
    9901, 6636, 19253, 11374, 4646, 8760, 10348, 4608, 6134, 13230, 17367, 6197, 16549, 5210, 8024, 17861,
    1046, 7985, 15911, 8536, 6499, 12224, 13760, 3694, 5638, 14530, 9031, 4188, 12511, 13033, 14609, 17642,
    14913, 4307, 17437, 20489, 15741, 7668, 20415, 14757, 9084, 11539, 2481, 16708, 19396, 5945, 5615,
    12071, 10546, 13052, 14489, 11928, 142, 20496, 10644, 4954, 3367, 20360, 7254, 2857, 13467, 4813, 565,
    16537, 16302, 14524, 11813, 14951, 13188, 20365, 5338, 12798, 16434, 12238, 3120, 5778, 18358, 15663,
    4748, 5769, 140, 12925, 6043, 19031, 20636, 20321, 18792, 8330, 15434, 9579, 13403, 8732, 11277,
)

DECIMALES = {
    "ratio_fibres_matrice": 3, "temperature_cuisson": 0, "pression_compactage": 2, "duree_polymerisation": 2,
    "taux_humidite_resine": 2, "densite_fibres": 3, "vitesse_refroidissement": 2, "taux_additifs": 2,
    "resistance_traction_MPa": 1,
}


def telecharger_california_housing():
    """Télécharge le jeu par scikit-learn (copie locale réutilisée si elle existe) ; message clair sans connexion."""
    try:
        return fetch_california_housing(as_frame=True).frame
    except OSError as erreur:
        raise SystemExit(
            "Connexion impossible : le jeu California Housing est téléchargé par scikit-learn à la première "
            "utilisation.\nRétablissez l'accès au réseau puis relancez ce script. Aucun fichier n'a été écrit.\n"
            f"Détail : {erreur}"
        )


def transformer(source):
    """Réinterprète les huit variables et la cible en réglages de procédé et en résistance (20 640 lignes)."""
    return pd.DataFrame({
        "ratio_fibres_matrice": source["MedInc"],
        "temperature_cuisson": source["HouseAge"] * 10 + 100,
        "pression_compactage": source["AveRooms"] * 0.5 + 0.5,
        "duree_polymerisation": source["AveBedrms"] * 10 + 30,
        "taux_humidite_resine": source["Population"] * 0.01 + 0.2,
        "densite_fibres": source["AveOccup"],
        "vitesse_refroidissement": source["Latitude"],
        "taux_additifs": source["Longitude"] + 125,
        "resistance_traction_MPa": source["MedHouseVal"] * 100 + 200,
    })


def jeu_complet(source):
    """Resistance_Traction_Composite : les 20 640 districts, taux d'additifs arrondi à deux décimales."""
    tableau = transformer(source)
    tableau["taux_additifs"] = tableau["taux_additifs"].round(2)
    return tableau


def jeu_echantillon(source):
    """Resistance_Composite : 2 000 districts choisis par position, puis colonnes arrondies."""
    tableau = transformer(source).iloc[list(POSITIONS_ECHANTILLON)].reset_index(drop=True)
    for colonne, decimales in DECIMALES.items():
        tableau[colonne] = tableau[colonne].round(decimales)
    return tableau


def controler(source, complet, echantillon):
    """Vérifie les valeurs clés ; une alerte signale que la source a changé."""
    assert source.shape == (20640, 9), f"dimensions inattendues de la source : {source.shape}"
    assert round(float(source["MedHouseVal"].sum()), 3) == 42695.041, "somme de la cible de la source inattendue"
    assert complet.shape == (20640, 9) and echantillon.shape == (2000, 9)
    assert len(set(POSITIONS_ECHANTILLON)) == 2000
    cible = "resistance_traction_MPa"
    assert (complet[cible].min(), complet[cible].max()) == (214.999, 700.001)
    assert round(float(complet[cible].mean()), 4) == 406.8558
    assert (echantillon[cible].min(), echantillon[cible].max()) == (233.2, 700.0)
    assert round(float(echantillon[cible].mean()), 4) == 411.0494
    assert int((echantillon[cible] == 700).sum()) == 106


def construire(dossier, jeux):
    """Télécharge, transforme, contrôle, puis écrit les classeurs demandés dans le dossier."""
    source = telecharger_california_housing()
    complet, echantillon = jeu_complet(source), jeu_echantillon(source)
    controler(source, complet, echantillon)
    dossier.mkdir(parents=True, exist_ok=True)
    ecrits = []
    for jeu in jeux:
        tableau = complet if jeu == "Resistance_Traction_Composite" else echantillon
        chemin = dossier / JEUX[jeu]
        tableau.to_excel(chemin, index=False, engine="openpyxl")
        ecrits.append((chemin, tableau))
    return ecrits


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description="Construit les classeurs dérivés de California Housing.")
    analyseur.add_argument("dossier", nargs="?", type=Path,
                           default=Path(__file__).resolve().parent.parent / "donnees",
                           help="dossier de sortie (par défaut : donnees/ à la racine du dépôt)")
    analyseur.add_argument("--jeu", choices=sorted(JEUX), help="ne construire que ce jeu (par défaut : les deux)")
    options = analyseur.parse_args()
    for chemin, tableau in construire(options.dossier, [options.jeu] if options.jeu else sorted(JEUX)):
        print(f"Jeu construit : {chemin.name} ({tableau.shape[0]} lignes, {tableau.shape[1]} colonnes)")
