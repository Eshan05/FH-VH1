"""Manual raw-image picks. No model imports. Half-resolution crop coordinates."""
# IDs local to clip; boxes (centre x/y, width, height) in each of three frames.
# L: raw/2 minus (160,600), x in [50,520), y in [30,300), y+.48x >=230.
# R: raw/2 minus (1200,0), x in [200,590), 457 <= y+.64x < 540.
# m/o painted median/outer, ? ambiguous. L no claim of paint.
sets = {
9852: ('B',30,[
('van',53,40,'mm',[(259,324),(244,332)]),
('tricycle',29,25,'oo',[(239,362),(226,370)]),
('car',46,35,'oo',[(289,346),(276,353)]),
('motorcycle',20,14,'oo',[(271,376),(242,384)]),
('car',54,43,'oo',[(353,304),(341,312)]),
('car',43,35,'oo',[(425,252),(409,263)]),
('car',47,40,'oo',[(470,210),(454,219)]),
('car',46,36,'mm',[(496,163),(437,199)]),
('bus',119,89,'oo',[(592,133),(569,147)]),
('car',47,38,'mm',[(648,69),(604,94)]),
('motorcycle',22,17,'oo',[(223,385),(206,395)]),
]),
3906: ('L',12,[
('motorcycle',26,16,'---',[(75,270),(110,252),(143,236)]),
('motorcycle',25,16,'---',[(209,221),(248,201),(285,181)]),
('car',53,39,'---',[(266,168),(298,151),(327,135)]),
('motorcycle',22,16,'---',[(491,67),(530,47),None]),
('car',46,36,'---',[(510,82),(517,79),(522,77)]),
('motorcycle',23,16,'---',[(359,228),(315,250),(270,274)]),
('motorcycle',23,16,'---',[(413,232),(386,247),(357,265)]),
('motorcycle',22,16,'---',[(401,257),(371,275),(341,296)]),
('car',56,44,'---',[(495,168),(461,186),(425,206)])]),
9660: ('L',12,[
('truck',70,45,'---',[(81,271),(107,255),(131,240)]),
('motorcycle',25,16,'---',[(224,195),(252,180),(281,164)]),
('motorcycle',25,16,'---',[(276,191),(307,175),(334,159)]),
('motorcycle',27,16,'---',[(263,215),(297,197),(330,179)]),
('motorcycle',26,17,'---',[(326,158),(356,143),(383,130)]),
('motorcycle',25,17,'---',[(338,194),(380,173),(417,153)]),
('motorcycle',24,16,'---',[(345,127),(371,114),(395,100)]),
('motorcycle',22,15,'---',[(420,94),(445,80),(470,68)]),
('car',54,39,'---',[(406,128),(432,114),(458,100)]),
('motorcycle',24,16,'---',[(469,134),(496,120),(526,105)]),
('motorcycle',23,16,'---',[(391,233),(351,255),(310,279)]),
('tricycle',33,27,'---',[(502,216),(476,231),(450,245)]),
('motorcycle',25,16,'---',[(24,296),(54,284),(77,272)]),
('motorcycle',25,16,'---',[(4,332),(42,315),(84,296)])]),
5700: ('L',12,[('car',56,41,'---',[(452,127),(486,110),(518,92)])]),
8452: ('R',30,[
('car',48,38,'mmm',[(313,276),(264,309),(215,337)]),
('car',51,39,'ooo',[(280,330),(229,364),(176,398)]),
('tricycle',29,25,'mmm',[(512,156),(457,190),(403,224)]),
('motorcycle',19,15,'ooo',[(494,220),(524,199),(562,180)]),
('car',44,34,'mmm',[(622,85),(566,119),(509,157)])]),
}
# Geometric halves only: clear centres relative to divider and outside edge.
halves={3906:{0:'o',2:'o',3:'o',5:'m',8:'m'},3918:{0:'o',2:'o',5:'m',8:'m'},
3930:{0:'o',2:'o',5:'m',8:'m'},9660:{0:'o',1:'o',5:'m',6:'o',7:'o',9:'m',10:'m',11:'o'},
9672:{0:'o',1:'o',5:'m',6:'o',7:'o',9:'m',10:'m',11:'o'},9684:{0:'o',1:'o',5:'m',6:'o',7:'o',10:'m',11:'o'}}
# Additional independent stripe-side picks on congested inbound carriageway.
lanes={
9852:[(259,324,'m'),(289,346,'o'),(353,304,'o'),(425,252,'o'),(470,210,'o'),(496,163,'m'),(592,133,'o')],
9882:[(244,332,'m'),(276,353,'o'),(341,312,'o'),(409,263,'o'),(454,219,'o'),(437,199,'m'),(569,147,'o')],
9660:[(392,244,'m'),(369,290,'o'),(492,204,'o'),(584,142,'o'),(639,101,'o'),(312,302,'o'),(328,257,'m')],
9690:[(364,260,'m'),(351,303,'o'),(465,230,'o'),(557,158,'o'),(615,118,'o')],
9720:[(336,283,'m'),(335,311,'o'),(440,242,'o'),(531,177,'o'),(586,135,'o')],
}
# Large vehicles (cars/vans/trucks/buses, not three-wheelers). 8242..8956.
# Through from left across median tips, turn from upper right past zebra,
# and through from upper right to left. Count only visibly completed paths.
# Review of wide0/9: the white car ahead of the ambulance and the
# ambulance make it through; the dark SUV is still in the junction.
# The white car, grey car and red car pass the lower-right zebra.
# Exclude the opposite straight movement: its origins are unclear.
turns={'SE-W > NW-W':2,'NW-E > south':3,'SE-W > south':0}
# Retrospective positives: outer painted lane, visible front to rear,
# upstream clipping at crop edge. Manual half-resolution reference pixels.
# Extended crop positives.jpg includes the bus nose and the stationary
# median line with riders between cars. Exclude approaching vehicles still
# closing the gap, not parked vehicles on the kerb. Ends are visual picks.
queues={(11930,'outer'):((174,397),(714,59)),(11960,'outer'):((171,399),(711,58)),
        (11930,'median'):((126,402),(379,225)),(11960,'median'):((123,404),(372,231))}
negatives=[3930,3960,5700,5730,8452,8482,8512]
# Pure image distances between separately picked centres (never km/h).
motion=[(3906,2),(3906,5),(9660,0),(9660,8),(9660,10),(9660,11),(8452,0),(8452,2)]
