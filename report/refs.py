"""Reference registry (APA-like author-year entries, numbered in order of first citation, IEEE-style brackets as in
the BTP report). DOIs were checked against the Crossref API (see report/check_refs.py)."""

REFS = {
    "census": 'U.S. Census Bureau, “Current Population Survey, Annual Social and Economic Supplement (CPS ASEC), public-use microdata files, 2019-2026,” 2026. [Online]. Available: https://www.census.gov/data/datasets/time-series/demo/cps/cps-asec.html',
    "censustech": 'U.S. Census Bureau and U.S. Bureau of Labor Statistics, “Current Population Survey: Design and Methodology,” Technical Paper 77, Oct. 2019. [Online]. Available: https://www.census.gov/programs-surveys/cps/technical-documentation/complete.html',
    "fred": 'U.S. Bureau of Labor Statistics, “Consumer Price Index for All Urban Consumers: All Items in U.S. City Average (CPIAUCSL),” retrieved from FRED, Federal Reserve Bank of St. Louis, 2026. [Online]. Available: https://fred.stlouisfed.org/series/CPIAUCSL',
    "becker": 'G. S. Becker, <i>Human Capital: A Theoretical and Empirical Analysis, with Special Reference to Education</i>. New York, NY, USA: NBER and Columbia University Press, 1964.',
    "mincer": 'J. Mincer, <i>Schooling, Experience, and Earnings</i>. New York, NY, USA: NBER and Columbia University Press, 1974.',
    "heckman79": 'J. J. Heckman, “Sample selection bias as a specification error,” <i>Econometrica</i>, vol. 47, no. 1, pp. 153-161, 1979, doi: 10.2307/1912352.',
    "heckman74": 'J. J. Heckman, “Shadow prices, market wages, and labor supply,” <i>Econometrica</i>, vol. 42, no. 4, pp. 679-694, 1974, doi: 10.2307/1913937.',
    "gronau": 'R. Gronau, “Wage comparisons - a selectivity bias,” <i>Journal of Political Economy</i>, vol. 82, no. 6, pp. 1119-1143, 1974, doi: 10.1086/260267.',
    "mroz": 'T. A. Mroz, “The sensitivity of an empirical model of married women’s hours of work to economic and statistical assumptions,” <i>Econometrica</i>, vol. 55, no. 4, pp. 765-799, 1987, doi: 10.2307/1911029.',
    "killingsworth": 'M. R. Killingsworth and J. J. Heckman, “Female labor supply: A survey,” in <i>Handbook of Labor Economics</i>, vol. 1, O. Ashenfelter and R. Layard, Eds. Amsterdam: North-Holland, 1986, pp. 103-204, doi: 10.1016/S1573-4463(86)01005-2.',
    "oaxaca": 'R. Oaxaca, “Male-female wage differentials in urban labor markets,” <i>International Economic Review</i>, vol. 14, no. 3, pp. 693-709, 1973, doi: 10.2307/2525981.',
    "blinder": 'A. S. Blinder, “Wage discrimination: Reduced form and structural estimates,” <i>Journal of Human Resources</i>, vol. 8, no. 4, pp. 436-455, 1973, doi: 10.2307/144855.',
    "neumark": 'D. Neumark, “Employers’ discriminatory behavior and the estimation of wage discrimination,” <i>Journal of Human Resources</i>, vol. 23, no. 3, pp. 279-295, 1988, doi: 10.2307/145830.',
    "reimers": 'C. W. Reimers, “Labor market discrimination against Hispanic and Black men,” <i>Review of Economics and Statistics</i>, vol. 65, no. 4, pp. 570-579, 1983, doi: 10.2307/1935925.',
    "cotton": 'J. Cotton, “On the decomposition of wage differentials,” <i>Review of Economics and Statistics</i>, vol. 70, no. 2, pp. 236-243, 1988, doi: 10.2307/1928307.',
    "jann": 'B. Jann, “The Blinder-Oaxaca decomposition for linear regression models,” <i>The Stata Journal</i>, vol. 8, no. 4, pp. 453-479, 2008, doi: 10.1177/1536867X0800800401.',
    "ffl09": 'S. Firpo, N. M. Fortin, and T. Lemieux, “Unconditional quantile regressions,” <i>Econometrica</i>, vol. 77, no. 3, pp. 953-973, 2009, doi: 10.3982/ECTA6822.',
    "flf11": 'N. Fortin, T. Lemieux, and S. Firpo, “Decomposition methods in economics,” in <i>Handbook of Labor Economics</i>, vol. 4A, O. Ashenfelter and D. Card, Eds. Amsterdam: Elsevier, 2011, pp. 1-102, doi: 10.1016/S0169-7218(11)00407-2.',
    "koenker": 'R. Koenker and G. Bassett, “Regression quantiles,” <i>Econometrica</i>, vol. 46, no. 1, pp. 33-50, 1978, doi: 10.2307/1913643.',
    "blaukahn17": 'F. D. Blau and L. M. Kahn, “The gender wage gap: Extent, trends, and explanations,” <i>Journal of Economic Literature</i>, vol. 55, no. 3, pp. 789-865, 2017, doi: 10.1257/jel.20160995.',
    "blaukahn13": 'F. D. Blau and L. M. Kahn, “Female labor supply: Why is the United States falling behind?,” <i>American Economic Review</i>, vol. 103, no. 3, pp. 251-256, 2013, doi: 10.1257/aer.103.3.251.',
    "goldin06": 'C. Goldin, “The quiet revolution that transformed women’s employment, education, and family,” <i>American Economic Review</i>, vol. 96, no. 2, pp. 1-21, 2006, doi: 10.1257/000282806777212350.',
    "goldin14": 'C. Goldin, “A grand gender convergence: Its last chapter,” <i>American Economic Review</i>, vol. 104, no. 4, pp. 1091-1119, 2014, doi: 10.1257/aer.104.4.1091.',
    "goldinmitchell": 'C. Goldin and J. Mitchell, “The new life cycle of women’s employment: Disappearing humps, sagging middles, expanding tops,” <i>Journal of Economic Perspectives</i>, vol. 31, no. 1, pp. 161-182, 2017, doi: 10.1257/jep.31.1.161.',
    "kleven": 'H. Kleven, C. Landais, and J. E. Søgaard, “Children and gender inequality: Evidence from Denmark,” <i>American Economic Journal: Applied Economics</i>, vol. 11, no. 4, pp. 181-209, 2019, doi: 10.1257/app.20180010.',
    "albrecht": 'J. Albrecht, A. Björklund, and S. Vroman, “Is there a glass ceiling in Sweden?,” <i>Journal of Labor Economics</i>, vol. 21, no. 1, pp. 145-177, 2003, doi: 10.1086/344126.',
    "arulampalam": 'W. Arulampalam, A. L. Booth, and M. L. Bryan, “Is there a glass ceiling over Europe? Exploring the gender pay gap across the wage distribution,” <i>ILR Review</i>, vol. 60, no. 2, pp. 163-186, 2007, doi: 10.1177/001979390706000201.',
    "card": 'D. Card, “The causal effect of education on earnings,” in <i>Handbook of Labor Economics</i>, vol. 3A, O. Ashenfelter and D. Card, Eds. Amsterdam: Elsevier, 1999, pp. 1801-1863, doi: 10.1016/S1573-4463(99)03011-4.',
    "lemieux": 'T. Lemieux, “The “Mincer equation” thirty years after Schooling, Experience, and Earnings,” in <i>Jacob Mincer: A Pioneer of Modern Labor Economics</i>, S. Grossbard, Ed. Boston, MA, USA: Springer, 2006, pp. 127-145, doi: 10.1007/0-387-29175-X_11.',
    "hlt": 'J. J. Heckman, L. J. Lochner, and P. E. Todd, “Earnings functions, rates of return and treatment effects: The Mincer equation and beyond,” in <i>Handbook of the Economics of Education</i>, vol. 1, E. Hanushek and F. Welch, Eds. Amsterdam: Elsevier, 2006, pp. 307-458, doi: 10.1016/S1574-0692(06)01007-5.',
    "mulligan": 'C. B. Mulligan and Y. Rubinstein, “Selection, investment, and women’s relative wages over time,” <i>Quarterly Journal of Economics</i>, vol. 123, no. 3, pp. 1061-1110, 2008, doi: 10.1162/qjec.2008.123.3.1061.',
    "hirsch": 'B. T. Hirsch and E. J. Schumacher, “Match bias in wage gap estimates due to earnings imputation,” <i>Journal of Labor Economics</i>, vol. 22, no. 3, pp. 689-722, 2004, doi: 10.1086/383112.',
    "alon": 'T. Alon, M. Doepke, J. Olmstead-Rumsey, and M. Tertilt, “The impact of COVID-19 on gender equality,” NBER Working Paper 26947, 2020, doi: 10.3386/w26947.',
    "albanesi": 'S. Albanesi and J. Kim, “Effects of the COVID-19 recession on the US labor market: Occupation, family, and gender,” <i>Journal of Economic Perspectives</i>, vol. 35, no. 3, pp. 3-24, 2021, doi: 10.1257/jep.35.3.3.',
    "goldin22": 'C. Goldin, “Understanding the economic impact of COVID-19 on women,” <i>Brookings Papers on Economic Activity</i>, vol. 2022, no. 1, pp. 65-139, 2022, doi: 10.1353/eca.2022.0019.',
    "wooldridge": 'J. M. Wooldridge, <i>Econometric Analysis of Cross Section and Panel Data</i>, 2nd ed. Cambridge, MA, USA: MIT Press, 2010.',
    "cameron": 'A. C. Cameron and D. L. Miller, “A practitioner’s guide to cluster-robust inference,” <i>Journal of Human Resources</i>, vol. 50, no. 2, pp. 317-372, 2015, doi: 10.3368/jhr.50.2.317.',
    "solon": 'G. Solon, S. J. Haider, and J. M. Wooldridge, “What are we weighting for?,” <i>Journal of Human Resources</i>, vol. 50, no. 2, pp. 301-316, 2015, doi: 10.3368/jhr.50.2.301.',
    "hosmer": 'D. W. Hosmer, S. Lemeshow, and R. X. Sturdivant, <i>Applied Logistic Regression</i>, 3rd ed. Hoboken, NJ, USA: Wiley, 2013, doi: 10.1002/9781118548387.',
    "efron": 'B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. New York, NY, USA: Chapman and Hall/CRC, 1994, doi: 10.1201/9780429246593.',
    "statsmodels": 'S. Seabold and J. Perktold, “Statsmodels: Econometric and statistical modeling with Python,” in <i>Proc. 9th Python in Science Conf. (SciPy)</i>, 2010, pp. 92-96, doi: 10.25080/Majora-92bf1922-011.',
    "repo": 'S. Choudhary, A. Lodhi, and P. Bisht, “us-labour-market-cps: code, notebooks and results for this report,” GitHub repository, 2026. [Online]. Available: https://github.com/Onethybeing/us-labour-market-cps',
}


class Citer:
    def __init__(self):
        self.order = []

    def __call__(self, *keys):
        nums = []
        for k in keys:
            if k not in REFS:
                raise KeyError(k)
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        nums = sorted(set(nums))
        parts, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            parts.append(f"[{nums[i]}]" if j == i else (f"[{nums[i]}], [{nums[j]}]" if j == i + 1 else f"[{nums[i]}]-[{nums[j]}]"))
            i = j + 1
        return ", ".join(parts)
