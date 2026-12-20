"""Anant Analytics v2. No user data cache, external AI or API keys."""
from io import BytesIO
import ast, operator, textwrap, inspect
from html import escape
from zipfile import ZipFile
from threading import RLock
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy import stats
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages

st.set_page_config(page_title='Anant Analytics • SRTMU',page_icon='📊',layout='wide')
st.markdown("""<style>
.block-container{padding-top:3.7rem;max-width:1440px}
.hero{background:linear-gradient(115deg,#122250,#2449a5 56%,#007974);border-radius:20px;color:white;padding:22px 28px;margin-bottom:18px}
.hero b{font-size:2rem;letter-spacing:-1px}.hero small{letter-spacing:2px;color:#b9fcf0}
.aa{padding:16px 18px;border-radius:16px;color:white;min-height:112px;margin-bottom:10px}
.aa strong{font-size:1.8rem;display:block;overflow-wrap:anywhere}.aa span{font-size:0.94rem}
[data-testid="stSidebar"] h2{color:#248ca1}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="hero"><small>SRTM UNIVERSITY, NANDED &nbsp; / &nbsp; SCHOOL OF MATHEMATICAL SCIENCES + IQAC</small><br><b>Anant Analytics</b> &nbsp; 2.0<br>Explore data &nbsp; · &nbsp; Test a question &nbsp; · &nbsp; Visualise mathematics</div>',unsafe_allow_html=True)
st.sidebar.header("Anant Analytics")
mode=st.sidebar.radio('Workspace',['Dashboard','Survey & frequency','2D & 3D charts','Statistical tests','Data & reports','Maths lab','Graph theory'])
palettes={'Ocean & coral':['#1460CC','#00877C','#D95532','#7952C8','#C58A08','#008AAF','#BD4684'],
          'Orchid':['#692FAC','#B82D77','#2968D8','#CC5B12','#008B85'],
          'Ocean':['#153B74','#007898','#16A89E','#3589CD','#725BD0']}
C=palettes[st.sidebar.selectbox('Colour palette',list(palettes))]
def cards(items):
    for col,(k,v),c in zip(st.columns(len(items)),items,C):
        col.markdown(f'<div class="aa" style="background:linear-gradient(120deg,{c}, {c}df)"><span>{escape(str(k))}</span><strong>{escape(str(v))}</strong></div>',unsafe_allow_html=True)
def plot(fig,title,height=460,key=None):
    fig.update_layout(title=dict(text=escape(str(title)),font_size=17),height=height,template='plotly_white',
        margin=dict(t=72,b=50,l=45,r=34),colorway=C,font=dict(size=13,color='#233955'),
        paper_bgcolor='white',plot_bgcolor='#f6f9fd',hoverlabel=dict(font_size=14))
    st.plotly_chart(fig,theme=None,use_container_width=True,key=key,config={'displaylogo':False,
        'toImageButtonOptions':{'format':'png','scale':2,'filename':'Anant_chart'}})
    st.caption("Use the camera icon to save a PNG. Drag a 3D plot to rotate. Double-click to reset.")
def bars(labels,values,title,axis='Count',style='Horizontal bars',key=None):
    names=[str(k) for k in labels]
    vals=list(values)
    colours=[C[i%len(C)] for i in range(len(vals))]
    if style in ['Pie','Doughnut']:
        if min(vals)<0 or sum(vals)<=0:
            st.warning('A pie needs nonnegative values with a positive total.');return
        fig=go.Figure(go.Pie(labels=names,values=vals,sort=False,marker_colors=colours,
                            hole=.56 if style=='Doughnut' else 0,textinfo='value+percent'))
    else:
        horiz=style=='Horizontal bars'
        names=['<br>'.join(escape(l) for l in textwrap.wrap(v,30)) for v in names]
        fig=go.Figure(go.Bar(x=vals if horiz else names,y=names if horiz else vals,
            orientation='h' if horiz else 'v',marker_color=colours,text=[f'{x:,.3f}'.rstrip('0').rstrip('.') for x in vals],
            textposition='auto',cliponaxis=False))
        if horiz:
            fig.update_yaxes(autorange='reversed',type='category',automargin=True)
            fig.update_xaxes(title=axis,rangemode='tozero')
        else:
            fig.update_xaxes(type='category',automargin=True)
            fig.update_yaxes(title=axis,rangemode='tozero')
    plot(fig,title,max(375,min(930,len(vals)*49+140)),key)
def clean(t):
    def safe(v):
        if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')): return "'"+v
        return v
    out=t.map(safe);out.columns=[safe(str(k)) for k in out.columns];return out
def csv(t,name):
    st.download_button('Download '+name+' CSV',clean(t).to_csv(index=False).encode('utf-8-sig'),name+'.csv','text/csv')
def need(cond,msg):
    if not cond: st.info(msg);st.stop()
def sample(kind):
    rng=np.random.default_rng(22)
    n=500
    x=rng.integers(45,101,n)
    y=np.clip(15+.68*x+rng.normal(0,9,n),0,100)
    base=pd.DataFrame({'Attendance (%)':x,'Final marks':y.round(1),'Study hours':rng.uniform(1,6,n).round(1),'Programme':rng.choice(['BA','BSc','BCom'],n)})
    if kind=='Education':return base
    if kind=='Surface grid':
        u,v=np.meshgrid(np.linspace(-4,4,41),np.linspace(-4,4,41))
        return pd.DataFrame({'X':u.ravel(),'Y':v.ravel(),'Height':(np.sin(u)*np.cos(v)).ravel()})
    if kind=='Survey':
        return pd.DataFrame({'Role':rng.choice(['Teacher','Scholar'],n),'Experience':rng.choice(['Beginner','Intermediate','Advanced'],n),
          'Interests':rng.choice(['Writing, Visuals','Teaching, Writing','Data, Writing','Data, Teaching, Visuals'],n),'Rating':rng.integers(1,6,n)})
    if kind=='Commerce':
        return pd.DataFrame({'Date':pd.date_range('2024-01-01',periods=n),'Region':rng.choice(['North','South','West'],n),'Sales':x*110,'Cost':y*90,'Orders':rng.integers(6,70,n)})
    if kind=='Pharmacy':
        return pd.DataFrame({'Batch':rng.choice(['A','B','C'],n),'Before':x,'After':x+rng.normal(1,5,n).round(2),'Time (min)':rng.integers(5,60,n)})
    return pd.DataFrame({'Site':rng.choice(['Hill','Plain','Coast'],n),'Rainfall (mm)':x*2,'Soil moisture (%)':(y/2).round(1),'Temperature (C)':rng.normal(28,4,n).round(2)})
def read(f):
    if f.size>5000000:raise ValueError
    f.seek(0)
    if f.name.lower().endswith('.csv'):
        t=pd.read_csv(f,nrows=10001)
    else:
        with ZipFile(f) as z:
            if sum(i.file_size for i in z.infolist())>25000000:raise ValueError
        f.seek(0)
        with pd.ExcelFile(f,engine='openpyxl') as b:
            sheet=st.sidebar.selectbox('Sheet',b.sheet_names)
            t=b.parse(sheet,nrows=10001)
    if t.empty or len(t)>10000 or len(t.columns)>60:raise ValueError
    t.columns=[str(k).strip() for k in t]
    if not t.columns.is_unique or '' in t.columns:raise ValueError
    return t.replace([np.inf,-np.inf],np.nan)
def counts(d,g,w=None):
    x=d[g].dropna().astype(str)
    if w:
        v=d.loc[x.index,w]
        need(v.notna().all() and (v>=0).all() and (v%1==0).all(),'Use nonnegative whole counts without blanks.')
        return v.groupby(x,sort=False).sum()
    return x.value_counts(sort=False)
def multi(s,sep):
    return s.dropna().astype(str).map(lambda t:list(dict.fromkeys(k.strip() for k in t.split(sep) if k.strip()))).explode().dropna().value_counts()
def frequency(d,g,w=None,details=True,split=None):
    v=multi(d[g],split) if split else counts(d,g,w)
    need(len(v)>0 and v.sum()>0,'No positive total available for this selection.')
    total=int(v.sum())
    if details:
        order=st.selectbox('Sort categories',['Largest first','Smallest first','Alphabetical','Source order'])
        if order=='Alphabetical':v=v.sort_index()
        elif order!='Source order':v=v.sort_values(ascending=order=='Smallest first')
    else:v=v.sort_values(ascending=False)
    label='Selections' if split else 'Frequency'
    t=pd.DataFrame({'Category':v.index,label:v.values})
    if split:
        base=int(d[g].notna().sum())
        t['% answering']=100*v.values/base
        st.caption(f'{base} nonblank responses · choices counted once per response · percentages may exceed 100% in total.')
    elif w:
        question='Share of total counts'
        if g.strip().lower() in ['topic','topics','interests','areas of interest']:question='Multiple choices'
        if st.radio('Percentage basis',['Share of total counts','Multiple choices'],index=int(question=='Multiple choices'),horizontal=True)=='Multiple choices':
            base=st.number_input('Number of respondents (enter the actual total)',min_value=0,value=0,step=1)
            if base and base>=max(v): t['% of respondents']=100*v.values/base
            else:st.info('Enter a respondent total at least as large as the biggest category to show percentages. For Workshop_97_Demo Topics enter 97.')
        else:t['Percent']=100*v.values/total
    else:t['Percent']=100*v.values/total
    if 'Percent' in t and details and st.checkbox('Add cumulative % in displayed order (ordered categories only)'):
        t['Cumulative %']=t.Percent.cumsum()
    title='Distribution of '+g
    style='Horizontal bars'
    if details:
        style=st.selectbox('Display',['Horizontal bars','Vertical bars']+(['Pie','Doughnut'] if 'Percent' in t else []))
        title=st.text_input('Chart title',title)
    top=v.idxmax()
    msg=f'{top} leads with {v.max():,.0f} across {len(v)} categories.'
    if (v==v.max()).sum()>1:msg=f'{(v==v.max()).sum()} categories tie for the highest count of {v.max():,.0f}.'
    if t.shape[1]>2:msg+=f' Its share is {t.iloc[v.argmax(),2]:.2f}%.' if (v==v.max()).sum()==1 else ''
    if not w and not split:msg+=f' {d[g].isna().sum()} missing entries excluded.'
    st.info(msg)
    if len(v)>20:
        st.caption('Chart shows the first 20 categories. Full results are in the table.')
        style='Horizontal bars'
    bars(v.index[:20],v.values[:20],title,label,style)
    st.dataframe(t.round(2),hide_index=True)
    csv(t,'distribution')
    return t,msg
def profile(d):
    return pd.DataFrame({'Field':d.columns,'Type':d.dtypes.astype(str).values,'Valid':d.count().values,
        'Missing':d.isna().sum().values,'Missing %':(100*d.isna().mean()).round(2).values,'Distinct':d.nunique().values})
def summary(d,nums):
    if not nums:return pd.DataFrame()
    s=d[nums].describe().T.rename(columns={'50%':'Median','std':'Sample SD'})
    s['IQR']=s['75%']-s['25%']
    s['Mode (first)']=[d[k].mode().iloc[0] if d[k].nunique()<d[k].count() else np.nan for k in nums]
    return s.rename_axis('Field').reset_index()
@st.cache_resource
def lock():return RLock()
def pdf(tables,note):
    buf=BytesIO()
    with lock(),PdfPages(buf) as book:
        for name,t in tables.items():
            if t.empty:continue
            fig=Figure(figsize=(11.7,8.3));ax=fig.add_axes([.04,.08,.92,.73]);ax.axis('off')
            fig.text(.04,.924,'ANANT ANALYTICS    /    '+name,fontsize=18,color='#163F77',weight='bold')
            fig.text(.04,.84,textwrap.fill(note[:230],112),fontsize=10,parse_math=False)
            q=t.iloc[:18,:7].round(3)
            a=ax.table(cellText=[[str(z)[:26] for z in row] for row in q.values],colLabels=[str(x)[:23] for x in q],cellLoc='left',bbox=[0,1-.05*(len(q)+1),1,.05*(len(q)+1)])
            a.auto_set_font_size(False);a.set_fontsize(8)
            for (i,j),cell in a.get_celld().items():
                cell.get_text().set_parse_math(False)
                cell.set_edgecolor('white');cell.set_facecolor('#067C82' if i==0 else ['#EAF1FA','#F6F8FC'][i%2])
                if not i:cell.get_text().set_color('white')
            fig.text(.04,.04,'Preview • first 18 rows and 7 columns per table • labels shortened • full tables in Excel',fontsize=9)
            book.savefig(fig)
    return buf.getvalue()
def downloads(tables,note):
    with st.expander('Export report • Excel and PDF'):
        if st.button('Prepare report'):
            b=BytesIO()
            with pd.ExcelWriter(b,engine='openpyxl') as writer:
                for title,t in tables.items():
                    if not t.empty:clean(t).to_excel(writer,sheet_name=title,index=False)
                clean(pd.DataFrame({'Summary':[note]})).to_excel(writer,sheet_name='Notes',index=False)
            st.download_button('Excel report',b.getvalue(),'Anant_report.xlsx',on_click='ignore')
            st.download_button('PDF summary',pdf(tables,note),'Anant_report.pdf',on_click='ignore')
def charts(d,nums):
    choices=['Histogram','Box plot','Violin','Group means','Group totals','Line','Area']
    if len(nums)>1:choices+=['Scatter & linear fit','Correlation map']
    if len(nums)>2:choices+=['3D scatter','3D surface','Contour']
    kind=st.selectbox('Chart',choices)
    if kind=='Correlation map':
        cols=st.multiselect('Measures',nums,nums[:5],max_selections=12)
        need(len(cols)>=2,'Choose two measures.')
        m=d[cols].corr(min_periods=3)
        fig=go.Figure(go.Heatmap(z=m.values,x=cols,y=cols,colorscale='RdBu',reversescale=True,zmin=-1,zmax=1,texttemplate='%{z:.2f}'))
        st.caption('Pairwise Pearson correlations. At least three complete pairs. Blank means undefined.')
        csv(m.rename_axis('Measure').reset_index(),'correlations')
    else:
        x=st.selectbox('X / numeric measure',nums)
        v=d[x].dropna()
        need(len(v)>0,'Select a nonempty measure.')
        fig=go.Figure()
        if kind=='Histogram':fig.add_histogram(x=v,nbinsx=st.slider('Target bins',4,80,18),marker_color=C[0])
        elif kind in ['Box plot','Violin','Group means','Group totals']:
            gs=[k for k in d if k!=x and 0<d[k].nunique()<=30]
            groups=kind.startswith('Group')
            need(gs or not groups,'Choose a dataset with a grouping field of at most 30 distinct values.')
            g=st.selectbox('Group',gs if groups else [None]+gs)
            if groups:
                a=d.groupby(g)[x].agg(['count','mean','sum']).query('count>0')
                need(len(a),'No complete groups.')
                val='mean' if kind=='Group means' else 'sum'
                st.dataframe(a.round(4));csv(a.reset_index(),'groups')
                bars(a.index,a[val],st.text_input('Chart title',kind+' • '+x),val+' of '+x);return
            for label,z in (d.groupby(g) if g else [(x,d)]):
                if kind=='Box plot':fig.add_box(y=z[x],name=str(label))
                else:fig.add_violin(y=z[x],name=str(label),box_visible=True)
            fig.update_yaxes(title=x)
        elif kind in ['Line','Area']:
            k=st.selectbox('Horizontal axis (blank uses row order)',[None]+[i for i in d if i!=x])
            z=d.sort_values(k) if k else d
            fig.add_scatter(x=z[k] if k else np.arange(1,len(d)+1),y=z[x],mode='lines',fill='tozeroy' if kind=='Area' else None)
            fig.update_layout(xaxis_title=k or 'Row',yaxis_title=x)
        else:
            y=st.selectbox('Y / outcome',[i for i in nums if i!=x])
            if kind=='Scatter & linear fit':
                p=d[[x,y]].dropna()
                need(len(p)>=3 and p.nunique().min()>1,'Select two varying measures with three or more complete pairs.')
                m=stats.linregress(p[x],p[y]);a=np.array([p[x].min(),p[x].max()])
                fig.add_scatter(x=p[x],y=p[y],mode='markers',name='Data',opacity=.65)
                fig.add_scatter(x=a,y=m.intercept+m.slope*a,name='Linear fit',line_color=C[2])
                fig.update_layout(xaxis_title=x,yaxis_title=y)
                st.info(f'Complete pairs {len(p)} · Pearson r = {m.rvalue:.3f} · R² = {m.rvalue**2:.3f} · fitted y = {m.intercept:.4g} {m.slope:+.4g} x. Association does not establish cause.')
            else:
                z=st.selectbox('Z',[k for k in nums if k not in (x,y)])
                p=d[[x,y,z]].dropna()
                need(len(p),'No complete triples.')
                if kind=='3D scatter':
                    fig.add_scatter3d(x=p[x],y=p[y],z=p[z],mode='markers',marker=dict(color=p[z],colorscale='Viridis',size=4,opacity=.8))
                else:
                    need(2<=p[x].nunique()<=180 and 2<=p[y].nunique()<=180,'Use a rectangular grid with 2–180 distinct values per axis or select 3D scatter.')
                    grid=p.pivot_table(index=y,columns=x,values=z,aggfunc='mean')
                    need(not grid.isna().any().any(),'Grid has holes. Use 3D scatter for irregular data.')
                    st.caption('Repeated X–Y pairs use the mean Z value.')
                    fn=fig.add_surface if kind=='3D surface' else fig.add_contour
                    fn(x=grid.columns.to_numpy(),y=grid.index.to_numpy(),z=grid.values,colorscale='Viridis')
                fig.update_layout(scene=dict(xaxis_title=x,yaxis_title=y,zaxis_title=z),xaxis_title=x,yaxis_title=y)
    plot(fig,st.text_input('Chart title',kind),550)
def tests(d,nums):
    st.caption('Use individual observations. Choose a method appropriate to the design. Check independence, outliers and distributional assumptions. Missing values excluded per analysis.')
    test=st.selectbox('Method',['Cross-tab & chi-square','Pearson correlation','Spearman correlation','Simple regression','Multiple regression','Paired t-test','Welch t-test','One-way ANOVA','Mann–Whitney U','Kruskal–Wallis'])
    groups=[k for k in d if 2<=d[k].nunique()<=30]
    notes=''
    if test=='Multiple regression':
        need(len(nums)>=3,'Select a sheet with an outcome and at least two numeric predictors.')
        y=st.selectbox('Outcome',nums)
        options=[k for k in nums if k!=y]
        xs=st.multiselect('Predictors',options,options[:2],max_selections=12)
        need(len(xs)>=2,'Select at least two predictors.')
        a=d[[y]+xs].dropna()
        n=len(a);df=n-len(xs)-1
        need(df>0 and a[y].nunique()>1,'Need a varying outcome and more complete rows than estimated coefficients.')
        X=np.column_stack([np.ones(n),a[xs].to_numpy(dtype=float)])
        Y=a[y].to_numpy(dtype=float)
        need(np.linalg.cond(X)<1e10,'Predictors are redundant or poorly scaled. Remove duplicates and rescale.')
        beta=np.linalg.lstsq(X,Y,rcond=None)[0]
        fit=X@beta
        residual=Y-fit
        rss=residual@residual
        total=np.sum((Y-Y.mean())**2)
        need(rss>total*1e-14,'Near-perfect fit. Check whether a predictor contains the outcome.')
        r2=1-rss/total
        inv=np.linalg.pinv(X)
        se=np.sqrt(np.sum(inv**2,axis=1)*rss/df)
        margin=stats.t.ppf(.975,df)*se
        result=pd.DataFrame({'Term':['Intercept']+xs,'Coefficient':beta,'SE':se,'95% lower':beta-margin,
                            '95% upper':beta+margin,'p (two-sided)':2*stats.t.sf(abs(beta/se),df)})
        cards([('Complete rows',n),('R²',f'{r2:.4f}'),('Adjusted R²',f'{1-(1-r2)*(n-1)/df:.4f}')])
        st.dataframe(result,hide_index=True);csv(result,'regression')
        st.caption('OLS with intercept and classical standard errors. Check linearity, independent errors, constant variance and residual normality for small-sample tests.')
        fig=go.Figure(go.Scatter(x=fit,y=residual,mode='markers'))
        fig.add_hline(y=0,line_dash='dot')
        fig.update_layout(xaxis_title='Fitted values',yaxis_title='Residuals')
        plot(fig,'Residual check • '+y)
        return
    if test.startswith('Cross'):
        need(len(groups)>=2,'Two categorical fields with 2–30 levels are needed.')
        x=st.selectbox('Rows',groups);y=st.selectbox('Columns',[k for k in groups if k!=x])
        a=pd.crosstab(d[x],d[y]);need(min(a.shape)>=2,'Insufficient complete categories.')
        st.dataframe(a);st.caption('Row percentages');st.dataframe(a.div(a.sum(axis=1),axis=0).mul(100).round(2))
        csv(a.reset_index(),'crosstab')
        stat,p,df,e=stats.chi2_contingency(a,correction=False);n=a.values.sum()
        notes=f'Pearson χ², df = {df}. Minimum expected count {e.min():.2f}.'
        if e.min()<5:st.warning('Some expected counts are below five. The chi-square approximation may be unreliable.')
    else:
        need(nums,'Select a sheet with numeric measurements.')
        x=st.selectbox('Measure X',nums)
        if test in ['Welch t-test','One-way ANOVA','Mann–Whitney U','Kruskal–Wallis']:
            options=[g for g in groups if g!=x]
            need(options,'Include a category column with 2–30 levels.')
            y=st.selectbox('Independent groups',options)
            a=d[[x,y]].dropna()
            st.dataframe(a.groupby(y)[x].agg(['count','mean','std','median']).round(4))
            sets=[v[x].values for _,v in a.groupby(y)]
            need(len(sets)>=2 and min(map(len,sets))>=2 and a[x].nunique()>1,'Need at least two observations per group and variation.')
            if test in ['Welch t-test','Mann–Whitney U']:need(len(sets)==2,'Choose exactly two independent groups.')
            if test=='Welch t-test':stat,p=stats.ttest_ind(*sets,equal_var=False)
            elif test=='One-way ANOVA':
                stat,p=stats.f_oneway(*sets);notes='Classical ANOVA assumes comparable within-group variances and approximately normal residuals.'
            elif test=='Mann–Whitney U':stat,p=stats.mannwhitneyu(*sets)
            else:stat,p=stats.kruskal(*sets)
        else:
            need(len(nums)>=2,'Choose a sheet with two numeric measures.')
            y=st.selectbox('Measure Y',[k for k in nums if k!=x])
            a=d[[x,y]].dropna()
            need(len(a)>=3,'At least three complete pairs required.')
            if test=='Paired t-test':
                delta=a[x]-a[y];need(delta.std()>0,'Differences have no variation.')
                stat,p=stats.ttest_rel(a[x],a[y]);notes=f'Mean X − Y = {delta.mean():.4g}. Each row must be one matched pair.'
            else:
                need(a.nunique().min()>1,'Both variables must vary.')
                if test=='Simple regression':
                    m=stats.linregress(a[x],a[y]);stat,p=m.slope,m.pvalue
                    notes=f'Statistic = slope. Intercept {m.intercept:.4g}. R² = {m.rvalue**2:.4f}. Inspect residuals before inference.'
                elif test.startswith('Pearson'):stat,p=stats.pearsonr(a[x],a[y])
                else:stat,p=stats.spearmanr(a[x],a[y])
        n=len(a)
    need(np.isfinite([stat,p]).all(),'The statistic is undefined. Check for zero variance or insufficient data.')
    cards([('Complete N',n),('Statistic',f'{stat:.5g}'),('p-value',f'{p:.4g}')])
    st.write(notes)
    st.caption('Two-sided where applicable. A small p-value alone cannot establish practical importance or causality.')
    csv(pd.DataFrame([[test,x,y,n,stat,p,notes]],columns=['Method','X','Y','N','Statistic','p','Notes']),'test')
def expr(source,env):
    funcs={k:getattr(np,k) for k in ['sin','cos','tan','sqrt','exp','log','abs','sinh','cosh','arctan']}
    ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:np.divide,ast.Pow:np.power}
    tree=ast.parse(source.replace('^','**'),mode='eval')
    if len(list(ast.walk(tree)))>90:raise ValueError
    def calc(t):
        if isinstance(t,ast.Constant) and type(t.value) in (int,float):return float(t.value)
        if isinstance(t,ast.Name) and t.id in env:return env[t.id]
        if isinstance(t,ast.UnaryOp) and isinstance(t.op,(ast.UAdd,ast.USub)):
            return (-1 if isinstance(t.op,ast.USub) else 1)*calc(t.operand)
        if isinstance(t,ast.BinOp) and type(t.op) in ops:return ops[type(t.op)](calc(t.left),calc(t.right))
        if isinstance(t,ast.Call) and isinstance(t.func,ast.Name) and t.func.id in funcs and len(t.args)==1 and not t.keywords:
            return funcs[t.func.id](calc(t.args[0]))
        raise ValueError
    with np.errstate(all='ignore'):
        result=np.broadcast_to(calc(tree.body),env['x'].shape).copy()
        return np.where(np.isfinite(result),result,np.nan)
def maths():
    shape=st.selectbox('View',['3D surface','Contour','2D curve'])
    curve=shape=='2D curve'
    presets=['sin(a*x)','a*x^2','exp(-a*x^2)'] if curve else ['sin(a*x)*cos(y)','a*x^2-y^2','exp(-a*(x^2+y^2))','sin(a*sqrt(x^2+y^2))']
    fn=st.selectbox('Function',presets+['Custom'])
    if fn=='Custom':fn=st.text_input('Expression',presets[0],max_chars=140,key='custom'+str(curve))
    st.caption('Use * for multiplication, ^ for powers, pi, a, x and (for surfaces) y. Functions include sin, cos, tan, exp, log, sqrt and abs. Angles in radians.')
    a=st.slider('Parameter a',-5.,5.,1.,.1)
    lim=st.slider('Axis range',-20.,20.,(-5.,5.),.5)
    need(lim[1]>lim[0],'Choose a nonzero range.')
    t=np.linspace(*lim,1201 if curve else 101)
    env={'a':a,'pi':np.pi,'x':t}
    if not curve:env['x'],env['y']=np.meshgrid(t,t)
    try:z=expr(fn,env)
    except (SyntaxError,ValueError,TypeError,ArithmeticError,RecursionError):
        st.info('Check the formula, variables and brackets. Example: sin(a*x)');return
    need(np.isfinite(z).any(),'No finite values in this range.')
    fig=go.Figure()
    if curve:fig.add_scatter(x=t,y=z,mode='lines',line_color=C[0])
    else:
        fnplot=fig.add_surface if shape=='3D surface' else fig.add_contour
        fnplot(x=t,y=t,z=z,colorscale='Turbo')
    plot(fig,fn,555)
    st.caption('Sampled approximation. Inspect discontinuities separately.')
    csv(pd.DataFrame({'x':t,'y':z}) if curve else pd.DataFrame({'x':env['x'].ravel(),'y':env['y'].ravel(),'z':z.ravel()}),'coordinates')
def network():
    k=st.selectbox('Family',['Cycle','Path','Complete','Complete bipartite','Star','Wheel'])
    n=st.slider('Vertices',4 if k=='Wheel' else 3,30,7)
    a=np.zeros((n,n),int)
    u=2*np.pi*np.arange(n)/n;x,y=np.cos(u),np.sin(u)
    if k=='Complete':a[:]=1;np.fill_diagonal(a,0)
    elif k=='Complete bipartite':
        h=st.slider('First part',1,n-1,n//2);a[:h,h:]=1
        x=np.repeat([-1,1],[h,n-h]);y=np.r_[np.linspace(-1,1,h),np.linspace(-1,1,n-h)]
    else:
        start=int(k in ['Star','Wheel'])
        if start:
            a[0,1:]=1;u=2*np.pi*np.arange(n-1)/(n-1);x,y=np.r_[0,np.cos(u)],np.r_[0,np.sin(u)]
        if k!='Star':
            for i in range(start,n-1):a[i,i+1]=1
        if k in ['Cycle','Wheel']:a[start,-1]=1
    a=np.maximum(a,a.T);deg=a.sum(axis=1);D=np.diag(deg)
    cards([('Vertices',n),('Edges',a.sum()//2),('Maximum degree',deg.max())])
    xx=[];yy=[]
    for i,j in zip(*np.where(np.triu(a))):
        xx.extend([x[i],x[j],None]);yy.extend([y[i],y[j],None])
    fig=go.Figure(go.Scatter(x=xx,y=yy,mode='lines',line=dict(color='#94A9C7',width=1.4),hoverinfo='skip'))
    fig.add_scatter(x=x,y=y,mode='markers+text',text=[str(i+1) for i in range(n)],textfont_color='white',
        marker=dict(size=26,color=[C[i%len(C)] for i in range(n)]))
    fig.update_layout(showlegend=False,xaxis=dict(visible=False),yaxis=dict(visible=False,scaleanchor='x'))
    plot(fig,k,510)
    opts={'Adjacency':a,'Laplacian':D-a,'Signless Laplacian':D+a,'Degree':D}
    b=opts[st.selectbox('Matrix',list(opts))]
    idx=[f'v{i+1}' for i in range(n)];m=pd.DataFrame(b,index=idx,columns=idx)
    st.dataframe(m);st.write('Eigenvalues in ascending order');st.write(np.linalg.eigvalsh(b).round(6))
    csv(m.rename_axis('Vertex').reset_index(),'matrix')
def data():
    st.sidebar.info('Use synthetic or approved anonymous data only. Uploads go to the Streamlit server.')
    extra={'max_upload_size':5} if 'max_upload_size' in inspect.signature(st.file_uploader).parameters else {}
    f=st.sidebar.file_uploader('Excel or CSV • app limit 5 MB',type=['xlsx','csv'],**extra)
    st.sidebar.caption('Up to 10,000 rows × 60 columns. One header row. Excel expanded size ≤ 25 MB.')
    if f is None:
        kind=st.sidebar.selectbox('Practice dataset',['Education','Survey','Commerce','Pharmacy','Environment','Surface grid'])
        d=sample(kind)
        st.sidebar.download_button('Get sample CSV',d.to_csv(index=False),kind+'.csv','text/csv')
        st.caption('Synthetic practice data • '+kind)
    else:
        try:d=read(f)
        except Exception:
            st.error('Could not read this sheet. Check size limits, headers and format. Use UTF-8 CSV or an unencrypted XLSX with saved values.');return
    cats=[k for k in d if 1<=d[k].nunique()<=50]
    if cats and st.sidebar.checkbox('Filter rows'):
        field=st.sidebar.selectbox('Filter field',cats)
        options=sorted(d[field].dropna().astype(str).unique().tolist())
        chosen=st.sidebar.multiselect('Keep values (empty keeps all)',options)
        if chosen:d=d[d[field].astype(str).isin(chosen)]
    need(len(d)>0,'Clear filters to see rows.')
    nums=list(d.select_dtypes(include='number'))
    nums=[k for k in nums if d[k].count()>0]
    labels=[k for k in d if k not in nums and d[k].count()>0]
    need(nums or labels,'This sheet has no usable observations.')
    datafields=labels+nums
    weight=[k for k in nums if k.lower().strip() in ('count','participants','frequency','total count','number of participants','respondents','number of respondents','frequency count','freq')]
    guess=bool(weight and labels and len(d.columns)==2)
    layout=st.sidebar.selectbox('Data layout',['One row per record','Category totals'],index=int(guess))
    totals=layout=='Category totals'
    w=None
    if totals:
        need(nums and len(datafields)>1,'Choose a category plus a numeric count column, or change Data layout.')
        w=st.sidebar.selectbox('Count column',nums,index=nums.index(weight[0]) if weight else 0)
        need(d[w].notna().all() and (d[w]>=0).all() and (d[w]%1==0).all(),'Count column requires complete nonnegative whole numbers.')
        datafields=[k for k in datafields if k!=w]
    cards([('Sheet rows',f'{len(d):,}'),('Columns',len(d.columns)),('Missing cells',int(d.isna().sum().sum())),('Sum of counts' if w else 'Numeric fields',f'{int(d[w].sum()):,}' if w else len(nums))])
    if w:st.caption('Category totals selected. For multiple responses, the sum of counts measures selections. Set the respondent base separately.')
    if d.duplicated().sum():st.caption(f'{d.duplicated().sum()} repeated rows retained. Different participants can have identical answers.')
    if mode=='2D & 3D charts' and totals:
        st.caption('For pre-counted categories, use Survey & frequency for correct totals and shares.')
    if mode=='2D & 3D charts':
        if nums:charts(d,nums)
        else:st.info('Choose Survey & frequency for text-only data.')
        return
    if mode=='Statistical tests':
        need(not totals,'Statistical tests here require individual observations. Use a record-level sheet.')
        tests(d,nums);return
    s=summary(d,nums) if not totals else pd.DataFrame()
    tables={'Column checks':profile(d),'Numeric summary':s}
    note=f'{len(d)} rows, {len(d.columns)} columns, {d.isna().sum().sum()} missing cells. Repeated records retained.'
    if mode=='Data & reports':
        st.subheader('Data preview');st.dataframe(d.head(100));csv(d,'current_rows')
        st.subheader('Column checks');st.dataframe(tables['Column checks'],hide_index=True)
        if not s.empty:
            st.subheader('Descriptive statistics');st.dataframe(s.round(4),hide_index=True)
            st.caption('Sample SD uses n − 1. Mode shows the first tied value or a blank if every measurement is unique.')
            csv(s,'statistics')
        if w:tables['Input totals']=d
    else:
        details=mode=='Survey & frequency'
        if totals or details or labels:
            st.subheader('Category breakdown')
            split=None
            if not totals and details and st.checkbox('Multiple choices in one cell'):
                split=st.selectbox('Separator',[',',';','|','/'])
            g=st.selectbox('Category',datafields)
            t,msg=frequency(d,g,w,details,split)
            tables['Distribution']=t;note+=' '+g+': '+msg
        if mode=='Dashboard' and not totals and nums:
            st.subheader('Numeric overview')
            x=st.selectbox('Measure',nums)
            z=d[x].dropna()
            cards([('Mean',f'{z.mean():.2f}'),('Median',f'{z.median():.2f}'),('Minimum',f'{z.min():.2f}'),('Maximum',f'{z.max():.2f}')])
            st.caption(f'{len(z)} valid values. Check that the selected measure is not a numeric identifier.')
            if z.nunique()<=12:
                v=z.value_counts().sort_index()
                bars(v.index,v.values,x+' • frequency',style='Vertical bars',key='num')
            else:plot(go.Figure(go.Histogram(x=z,marker_color=C[1])),x+' • distribution')
            st.dataframe(s.round(3),hide_index=True)
            if len(nums)>1:
                a,b=nums[:2];p=d[[a,b]].dropna()
                if len(p)>2 and p.nunique().min()>1:
                    insight=f'For {len(p)} complete pairs, Pearson r between {a} and {b} is {p[a].corr(p[b]):.3f}. This describes association only.'
                    st.info(insight);note+=' '+insight
        with st.expander('Preview the first 20 records'):st.dataframe(d.head(20))
    downloads(tables,note)
st.subheader(mode)
if mode=='Maths lab':maths()
elif mode=='Graph theory':network()
else:data()
