import unittest
from analyze import checks
def samples():
    return [dict(x=.2,y=-.25,z=.01,center_inside=1,footprint_inside=1,floor_contact=1,linear_speed=0.,angular_speed=0.) for _ in range(10)]
class Tests(unittest.TestCase):
    def test_stable(self):
        self.assertTrue(checks(samples()))
        self.assertTrue(checks(samples(),foot=True))
    def test_airborne(self):
        d=samples();d[-1]['floor_contact']=0;self.assertFalse(checks(d))
    def test_crossing_outside(self):
        d=samples();d[-1]['center_inside']=0;self.assertFalse(checks(d))
    def test_spinning(self):
        d=samples();d[-1]['angular_speed']=.2;self.assertFalse(checks(d))
    def test_sliding(self):
        d=samples();d[-1]['linear_speed']=.02;self.assertFalse(checks(d))
    def test_drift(self):
        d=samples();d[-2]['x']+=.01;self.assertFalse(checks(d))
    def test_footprint(self):
        d=samples();d[-3]['footprint_inside']=0
        self.assertTrue(checks(d));self.assertFalse(checks(d,foot=True))
    def test_insufficient_frames(self):
        self.assertFalse(checks(samples()[:4]))
if __name__=='__main__':unittest.main(verbosity=2)
