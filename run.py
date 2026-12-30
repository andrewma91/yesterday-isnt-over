import sys
from pathlib import Path
from controllers.count import width
from verification import bounds
from verification import certificates as cert
from experiments import checks
from experiments import empirical as e
from experiments import horizon


def table(i):
    if i==1:
        print('Table 1 defines notation. It has no computed rows.')
        return
    if i==2:
        x = e.compare()
        keep = ((x.method=='reset') & x.data.isin(['housing','wine-random']) &
                x.target.isin(['nominal','reset_coverage_adjustment']))
        keep |= (x.method=='slack') & (x.target.isin(['adjusted_base','count_base']) |
                                       ((x.data=='wine-random') & (x.target=='0.07')))
        return x[keep]
    if i==3:
        return e.nominal().query('protocol!="pilot"')
    if i==4:
        return e.stress().query('method=="count" and case not in ["linear","strong"]')
    if i==5:
        return e.fit_table()
    if i==6:
        return e.starts()
    if i==7:
        save('finite',cert.finite())
        x = cert.stationary()
        for r in x.query('W==65536').itertuples():
            a = width(r.k/r.W)
            gain = r.guard-r.count_hi
            print('count, gain pp, share',r.k,(r.count-a)*r.W**(2/3),
                  100*gain,gain/(r.guard-a))
        print('word gain pp',100*(x['count']-x.word_hi)[x.k>1].dropna())
        return x
    if i==8:
        x = cert.words().query('W==10 and k==2')
        print('residual bounds',x.cost.min(),x.cost.max())
        return x[['word','bias']]
    if i==9:
        x = cert.finite()
        print('widest interval',max((x.reset_hi-x.reset).max(),(x.rolling_hi-x['rolling']).max()))
        print('least positive gap',(x['rolling']-x.reset_hi)[x.B>1].min())
        return x
    if i==10:
        return bounds.table()
    if i==11:
        return e.read('time')
    if i==12:
        return e.read('aci')
    if i==13:
        return horizon.table()
    raise ValueError('use table1 through table13')


def save(name,x):
    if x is not None:
        x.to_csv('out/'+name+'.csv',index=False)
        print(name)
        print(x.to_string(index=False))


def run(cmd,args):
    if cmd=='all':
        for key,last in [('table',13),('fig',14)]:
            for i in range(1,last+1):
                run(key+str(i),[])
        run('numbers',[])
    elif cmd.startswith('fig'):
        from figure_generation import plots
        plots.draw(int(cmd[3:]))
        print('out/'+cmd+'.png')
    elif cmd.startswith('table'):
        save(cmd,table(int(cmd[5:])))
    elif cmd=='numbers':
        save('sim',checks.summary(True))
        save('contrast',e.compare())
        save('nominal',e.nominal())
        save('horizon',horizon.evaluate())
        e.extras()
        checks.examples()
    elif cmd=='sim':
        save('sample',checks.simulate(*map(int,args)))
    elif cmd=='deploy':
        from experiments.deploy import replay
        replay(args[0],*map(int,args[1:]))
    elif cmd=='tune':
        from simulation import speed
        print(speed.tune(*map(int,args)))
    elif cmd=='sweep':
        checks.sweep(*map(int,args))
    elif cmd=='paths':
        checks.memories().to_csv('out/paths.csv',index=False)
    elif cmd=='verify':
        checks.rational()
        e.ranks()
    elif cmd=='bench':
        checks.timings(int(args[0]))
    elif cmd=='bands':
        save('bands',horizon.evaluate(True))
    else:
        tasks = dict(bounds=bounds.verify,short=horizon.rerun,
                     aci=checks.baselines,full=checks.full)
        if cmd not in tasks:
            raise SystemExit('use all, numbers, fig1..14, table1..13 or see readme.md')
        tasks[cmd]()


if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    run(sys.argv[1] if len(sys.argv)>1 else 'all',sys.argv[2:])
