select p.idx, n.objID, s.raMean, s.decMean, s.class as sourceClass, s.z_phot, s.z_photErr,
s.extrapolation_Photoz as extraZ, a.rKronRad, a.rmomentXX, a.rmomentXY, a.rmomentYY, t.rKronMag, t.gKronMag
into MyDB.HC_cones_68a4d7f
from MyDB.HC_centres_68a4d7f p
cross apply dbo.fGetNearbyObjEq(p.ra,p.dec,0.75) n
join HLSP_PS1_STRM.catalogRecordRowStore s on s.objID=n.objID
left join StackObjectThin t on s.objID=t.objID and t.primaryDetection=1 and s.class='GALAXY'
left join StackObjectAttributes a on a.objID=t.objID and a.uniquePspsSTid=t.uniquePspsSTid

