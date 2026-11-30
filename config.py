STATIONS = {
 'VIDP':('Delhi',550,300,75,None),'VIAR':('Amritsar',650,350,75,None),
 'VILK':('Lucknow',550,300,75,None),'VIDN':('Dehradun',1400,None,None,2400),
 'VISR':('Srinagar',1000,None,None,1700),'VIJU':('Jammu',800,None,None,None),
 'VEBN':('Varanasi',900,None,None,None),'VERP':('Raipur',550,300,None,1100),
 'VEGT':('Guwahati',1300,None,None,2300),'VECC':('Kolkata',550,300,75,None),
 'VEBS':('Bhubaneswar',550,300,None,None),'VABP':('Bhopal',550,300,None,None),
 'VNKT':('Kathmandu',2800,2200,None,None),'VICG':('Chandigarh',550,300,None,None),
 'VAUD':('Udaipur',900,None,None,None),'VAID':('Indore',800,None,None,None),
 'VERC':('Ranchi',1500,None,None,None)}
CATEGORIES=['CAT-I','CAT-II','CAT-III','NO ILS']
THRESHOLDS=[0,50,75,100,125,150,200,300,500,600,650,700,750,800,900,1000,1100,1200,1500,2000]
LEADS=list(range(30,721,30))+list(range(780,2881,60))
WINTER=[11,12,1,2,3]
MAX_AGE_MIN=180
MIN_REPORTS=4
MIN_CAL=30
MIN_TEST=30
LEAD_BOUNDS=[0,180,360,720,1440,2880]
PRED_BOUNDS=[0,100,300,550,1000,1500,2500,4000,6500,9000,10001]
def minima(station): return {k:v for k,v in zip(CATEGORIES,STATIONS[station][1:]) if v is not None}
def thresholds(station): return sorted(set(THRESHOLDS)|set(minima(station).values()))
