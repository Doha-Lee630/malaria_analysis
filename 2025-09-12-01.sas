/* ================================================================
   Quick Report (Age Continuous Version) - Tables & Figures + PDF
   - Age as continuous (switchable)
   - Model1 vs Model2 with Beta (95% CI), P
   - Outputs: Excel (3 sheets) + PDF (tables & figures) + PNG
   ================================================================ */

options nodate nonumber mprint;
ods graphics on;

/* ================== 사용자 설정 ================== */
%let age_mode   = CONT;   /* CONT=연속, CAT=범주 */
%let in_csv     = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\Total.csv;
%let out_xlsx   = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_quick_report.xlsx;
%let out_pdf    = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_quick_report.pdf;
%let out_figs   = C:\Users\muhan\Desktop\대학원\말라리아with교수님\말라리아\malaria_figs;  /* 존재해야 함 */

/* 변수 */
%let y_var      = New_num_sqrt;
%let age_var    = Age_at_baseline;
%let sex_var    = sex;

/* 공통 주요 연속 예측변수(추가 가능) */
%let base_cont  = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean;

/* Model 구성 (age_mode에 따라 age 포함 처리) */
%macro build_predictors;
  %global predictors_cont predictors_class model1_class model1_cont model2_class model2_cont;
  %if &age_mode = CONT %then %do;
     /* 나이 연속형을 연속 변수 세트에 포함 */
     %let predictors_cont = &age_var &base_cont;
     %let predictors_class= sex_cat;          /* 범주형: 성별만 */
     /* Model1: 나이 + 환경변수 */
     %let model1_class = ; 
     %let model1_cont  = &age_var &base_cont;
     /* Model2: Model1 + 성별 */
     %let model2_class = sex_cat;
     %let model2_cont  = &age_var &base_cont;
  %end;
  %else %do;  /* age 범주형 모드 */
     %let predictors_cont = &base_cont;
     %let predictors_class= age_grp sex_cat;
     %let model1_class = ; 
     %let model1_cont  = &base_cont;
     %let model2_class = age_grp sex_cat;
     %let model2_cont  = &base_cont;
  %end;
%mend;
%build_predictors;

/* 파일 체크 */
%macro assert_file_exists(path);
  %if %sysfunc(fileexist(&path))=0 %then %do;
    %put ERROR: 파일 없음: &path;
    %abort cancel;
  %end;
%mend;
%assert_file_exists(&in_csv);

/* 1) Import */
proc import datafile="&in_csv" out=work.total_data dbms=csv replace;
  guessingrows=max;
run;

/* 2) 전처리 */
data work.total_prep;
  set work.total_data;

  /* 성별 매핑 */
  length sex_cat $6;
  if vtype(&sex_var)='C' then do;
    select (upcase(strip(&sex_var)));
      when ('1','M','MALE','남','남자')  sex_cat='Male';
      when ('2','F','FEMALE','여','여자') sex_cat='Female';
      otherwise sex_cat='';
    end;
  end;
  else do;
    if &sex_var=1 then sex_cat='Male';
    else if &sex_var=2 then sex_cat='Female';
    else sex_cat='';
  end;

  /* 나이 범주 (age_mode=CAT일 때만 사용) */
  length age_grp $8;
  if      2 <= &age_var < 3 then age_grp='2';
  else if 3 <= &age_var < 5 then age_grp='3-4';
  else if 5 <= &age_var < 7 then age_grp='5-6';
  else if 7 <= &age_var < 8 then age_grp='7';
  else age_grp='';

  /* 종속변수 결측 제거 */
  if missing(&y_var) then delete;

  /* 사분위 등 추가 시 여기서 생성 가능 */
run;

/* 3) Excel 시작 */
ods excel file="&out_xlsx" options(embedded_titles='yes');

/* Table 1 Overall */
ods excel options(sheet_name="Table1_overall");
title "Table 1. Overall descriptive statistics (&age_mode age)";
proc means data=work.total_prep n nmiss mean std min p25 median p75 max;
  var &y_var &predictors_cont;
run;

/* Table 1 stratified */
ods excel options(sheet_name="Table1_strata");
title "Table 1b. Descriptives by sex (and age group if categorical)";
%if &age_mode = CAT %then %do;
  proc means data=work.total_prep n mean std;
    class age_grp sex_cat;
    var &y_var &predictors_cont;
  run;
%end;
%else %do;
  proc means data=work.total_prep n mean std;
    class sex_cat;
    var &y_var &predictors_cont;
  run;
%end;

/* 4) 모델 적합 (GLM) */
%macro run_glm(model_id=, class_vars=, cont_vars=);
  %local hasc;
  %let hasc=0; %if %length(&class_vars) %then %let hasc=1;

  proc glm data=work.total_prep;
    %if &hasc %then %do; class &class_vars; %end;
    model &y_var = %sysfunc(coalescec(&class_vars, ))
                   %sysfunc(coalescec(&cont_vars, ))
          / solution;
    ods output ParameterEstimates=work.pe_&model_id;
  quit;

  data work.parm_&model_id;
    set work.pe_&model_id;
    length Parameter_c $200 Factor $80 Level $80 RiskFactor $80 EffStr $60 Pstr $12;
    Parameter_c = coalescec(Parameter,"");
    Factor = scan(Parameter_c, 1, ' ');
    if lengthn(Parameter_c) > lengthn(Factor) then
       Level = strip(substr(Parameter_c, lengthn(Factor)+2));
    else Level='';
    if upcase(Factor)='INTERCEPT' then delete;

    Beta = Estimate; LCL=Estimate-1.96*StdErr; UCL=Estimate+1.96*StdErr;
    EffStr = cats(put(Beta,8.3),' (',put(LCL,8.3),', ',put(UCL,8.3),')');
    Pstr = put(Probt, pvalue6.3);

    select (lowcase(Factor));
      when ('age_grp')         RiskFactor='Age, years (categorical)';
      when ('sex_cat')         RiskFactor='Sex';
      when ("%lowcase(&age_var)") RiskFactor='Age, years';
      when ('hos_dis_km')      RiskFactor='Distance to hospital (km)';
      when ('built_dis_mean')  RiskFactor='Distance to built-up (mean)';
      when ('nightlight_mean') RiskFactor='Nightlight (mean)';
      when ('culti_dis_mean')  RiskFactor='Distance to cultivation (mean)';
      otherwise RiskFactor=Factor;
    end;

    keep RiskFactor Level EffStr Pstr Factor;
    rename EffStr=&model_id._Eff Pstr=&model_id._P;
  run;
%mend;

/* Model1 / Model2 실행 */
%run_glm(model_id=Model1, class_vars=&model1_class, cont_vars=&model1_cont);
%run_glm(model_id=Model2, class_vars=&model2_class, cont_vars=&model2_cont);

/* 5) 모델 병합 표 (Table 2) */
proc sql;
  create table work.model_join as
  select coalesce(a.RiskFactor,b.RiskFactor) as RiskFactor length=80,
         coalesce(a.Level,b.Level)           as Level length=80,
         a.Model1_Eff, a.Model1_P,
         b.Model2_Eff, b.Model2_P
  from work.parm_Model1 a
  full join work.parm_Model2 b
    on upcase(a.RiskFactor)=upcase(b.RiskFactor)
   and a.Level=b.Level
  order by case
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='AGE, YEARS' then 1
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='AGE, YEARS (CATEGORICAL)' then 2
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='SEX' then 3
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='DISTANCE TO HOSPITAL (KM)' then 4
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='DISTANCE TO BUILT-UP (MEAN)' then 5
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='NIGHTLIGHT (MEAN)' then 6
             when upcase(coalesce(a.RiskFactor,b.RiskFactor))='DISTANCE TO CULTIVATION (MEAN)' then 7
             else 99
           end,
           case when coalesce(a.Level,b.Level)='' then 0 else 1 end,
           Level;
quit;

ods excel options(sheet_name="Table2_models");
title "Table 2. Linear models (beta, 95% CI, P) - Age=&age_mode";
proc print data=work.model_join noobs label;
  var RiskFactor Level Model1_Eff Model1_P Model2_Eff Model2_P;
  label RiskFactor="Risk factor" Level="Level"
        Model1_Eff="Model 1: Beta (95% CI)" Model1_P="P"
        Model2_Eff="Model 2: Beta (95% CI)" Model2_P="P";
run;

/* 6) 상관 행렬 (나이 연속형 포함) */
%let corr_vars = %sysfunc(compbl(&predictors_cont));  /* 이미 age 포함됨 (CONT일 때) */

proc corr data=work.total_prep pearson nosimple outp=corr_raw noprint;
  var &corr_vars;
run;

data work.corr_long;
  set corr_raw;
  if _TYPE_='CORR';
  array v {*} &corr_vars;
  length X Y $40;
  do i=1 to dim(v);
    X=_NAME_;
    Y=vname(v{i});
    R=v{i};
    output;
  end;
  keep X Y R;
run;

ods excel options(sheet_name="Table3_correlations");
title "Table 3. Pearson correlations (includes age)";
proc sort data=work.corr_long; by X Y; run;
proc print data=work.corr_long noobs; run;

ods excel close;

/* 7) PDF (표 + 그림 함께) */
ods pdf file="&out_pdf" style=journal notoc;
title "Table 1. Overall descriptive statistics (&age_mode age)";
proc means data=work.total_prep n mean std min p25 median p75 max;
  var &y_var &predictors_cont;
run;

title "Table 2. Linear models (beta, 95% CI, P)";
proc print data=work.model_join noobs; run;

title "Table 3. Pearson correlations";
proc print data=work.corr_long noobs; run;

/* 그림 (PDF에도 포함) */
title "Figure 1. Distribution of &y_var";
proc sgplot data=work.total_prep;
  histogram &y_var / transparency=0.2;
  density &y_var;
run;

title "Figure 1b. Outcome by sex";
proc sgplot data=work.total_prep;
  vbox &y_var / category=sex_cat;
run;

/* Forest plot: Model2 */
data work.forest2;
  merge work.parm_Model2(in=a) work.pe_Model2(in=b rename=(Estimate=_Est StdErr=_SE));
  by Factor Level;
  if a and b;
  Beta=_Est; SE=_SE; LCL=Beta-1.96*SE; UCL=Beta+1.96*SE;
  length Term $120;
  Term = catx(':', RiskFactor, (ifc(Level='', 'Overall', Level)));
run;

proc sort data=work.forest2; by descending Beta; run;

title "Figure 2. Model 2 coefficients (beta 95% CI)";
proc sgplot data=work.forest2;
  highlow y=Term low=LCL high=UCL / type=line lineattrs=(thickness=2);
  scatter y=Term x=Beta / markerattrs=(symbol=circlefilled size=7);
  refline 0 / axis=x lineattrs=(pattern=shortdash);
  xaxis label="Beta (95% CI)";
  yaxis discreteorder=data;
run;

/* Correlation heatmap */
title "Figure 3. Correlation heatmap";
proc sgplot data=work.corr_long;
  heatmap x=X y=Y colorresponse=R / colormodel=(blue white red);
  text x=X y=Y text=R / textattrs=(size=7) transparency=0.25;
  xaxis display=(nolabel) fitpolicy=rotate;
  yaxis display=(nolabel);
run;

ods pdf close;

/* 8) PNG 별도 저장 (PPT용) */
ods listing gpath="&out_figs";
ods graphics / imagename="fig1_hist" imagefmt=png width=7in height=4.5in;
title "Figure 1. Distribution of &y_var";
proc sgplot data=work.total_prep;
  histogram &y_var / transparency=0.2;
  density &y_var;
run;

ods graphics / imagename="fig1b_box" imagefmt=png width=7in height=4.5in;
proc sgplot data=work.total_prep;
  vbox &y_var / category=sex_cat;
run;

ods graphics / imagename="fig2_forest" imagefmt=png width=7in height=5in;
proc sgplot data=work.forest2;
  highlow y=Term low=LCL high=UCL / type=line lineattrs=(thickness=2);
  scatter y=Term x=Beta / markerattrs=(symbol=circlefilled size=7);
  refline 0 / axis=x lineattrs=(pattern=shortdash);
  xaxis label="Beta (95% CI)";
  yaxis discreteorder=data;
run;

ods graphics / imagename="fig3_corr" imagefmt=png width=6.5in height=6in;
proc sgplot data=work.corr_long;
  heatmap x=X y=Y colorresponse=R / colormodel=(blue white red);
  text x=X y=Y text=R / textattrs=(size=7) transparency=0.25;
run;

title;
ods graphics off;
