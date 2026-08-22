from collect import root
from network_build import read,DEST,primary,write
from network_groups import annotate,groups,eligibility
from network_sections import attach_sections
from network_body import evidence,clips,cv2

cv2.setNumThreads(2)
k,_=read(DEST/str(primary))
attach_sections(k)
k["same_1m"]=k["same_2m"]=""
eligibility(k,retrospective=True)
annotate(k,groups(k,clearance=1.25))
checks=evidence(k,next(clips("main")))
write(checks,root/"queue-trial"/"direct.csv")
print(len(checks))
