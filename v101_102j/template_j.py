from fetch_j import *
def raw(live=False):
    return file(TE,'maketemplates/share_tmpls/all_templates.pkl',live)
if __name__=='__main__':print(len(raw('live' in sys.argv)))
