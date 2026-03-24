/* Base Full (with altitude) */
proc glm data=work.analysis;
  class sex_cat;
  model New_num_sqrt = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean
                       Age_at_baseline sex_cat Altitude_num / solution;
  ods output ParameterEstimates=pe_with;
  title "With Altitude";
quit;

/* Model without altitude */
proc glm data=work.analysis;
  class sex_cat;
  model New_num_sqrt = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean
                       Age_at_baseline sex_cat / solution;
  ods output ParameterEstimates=pe_without;
  title "Without Altitude";
quit;

/* 노출 계수 비교 */
data compare_beta;
  merge pe_with(rename=(Estimate=Beta_with StdErr=SE_with Probt=P_with))
        pe_without(rename=(Estimate=Beta_without StdErr=SE_without Probt=P_without));
  by Parameter;
  where upcase(Parameter) in ('HOS_DIS_KM','BUILT_DIS_MEAN','NIGHTLIGHT_MEAN','CULTI_DIS_MEAN');
  PctChange = 100* (Beta_with - Beta_without) / Beta_without;
run;

proc print data=compare_beta; title "Change in Exposure Betas when Removing Altitude"; run;

/* Partial F-test for altitude */
proc glm data=work.analysis;
  class sex_cat;
  model New_num_sqrt = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean
                       Age_at_baseline sex_cat Altitude_num;
  AltitudeTest: test h=Altitude_num;
  title "Partial F-test for Altitude";
quit;

/* 간단한 AIC 비교 (GLM이 AIC 바로 안 줌 → REG(모든 연속)/또는 GENMOD 활용).
   성별이 CLASS라 REG 사용 어렵다면 GENMOD(정규, identity)로 AIC 수집 */
proc genmod data=work.analysis;
  class sex_cat;
  model New_num_sqrt = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean
                       Age_at_baseline sex_cat / dist=normal link=identity;
  ods output Modelfit=fit_noalt;
  title "GENMOD AIC without Altitude";
run;

proc genmod data=work.analysis;
  class sex_cat;
  model New_num_sqrt = hos_dis_km built_dis_mean nightlight_mean culti_dis_mean
                       Age_at_baseline sex_cat Altitude_num / dist=normal link=identity;
  ods output Modelfit=fit_alt;
  title "GENMOD AIC with Altitude";
run;

data AIC_compare;
  merge fit_noalt(rename=(Value=AIC_noAlt) where=(Criterion='AIC'))
        fit_alt (rename=(Value=AIC_withAlt) where=(Criterion='AIC'));
  Diff = AIC_withAlt - AIC_noAlt; /* 음수면 Altitude 포함이 더 좋음 */
run;
proc print data=AIC_compare; title "AIC Difference (With - Without Altitude)"; run;
