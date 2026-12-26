from phase5 import freeze
import observability5,checkpoint5,recovery5,sys
if __name__=='__main__':
 freeze()
 if 'resume' not in sys.argv:observability5.run()
 checkpoint5.check()
 recovery5.run()
 recovery5.run('H',20)
 import eval5
 eval5.evaluate_all()
