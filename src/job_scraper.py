"""
Job Scraper - Scrapes real-time job listings from Internshala
FIXED VERSION
"""
import time
import json
from typing import List, Dict, Optional
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager


class InternshalaScraper:
    def __init__(self, headless: bool = True):
        """
        Initialize the Internshala scraper
        
        Args:
            headless: Run browser in headless mode (no GUI)
        """
        self.base_url = "https://internshala.com"
        self.headless = headless
        self.job_mapping = self._get_job_mapping()
        
    def _get_job_mapping(self) -> Dict[str, str]:
        """Job title to URL parameter mapping"""
        return {
            ".NET Development": "net development",
            "3D Printing": "3d printing",
            "Accounts": "accounts",
            "Acting": "acting",
            "Aerospace Engineering": "aerospace",
            "Agriculture & Food Engineering": "agriculture and food engineering",
            "Analytics": "analytics",
            "Android App Development": "android",
            "Angular.js Development": "angular.js development",
            "Animation": "animation",
            "Architecture": "architecture",
            "Artificial Intelligence (AI)": "artificial intelligence (ai)",
            "ASP.NET Development": "asp.net",
            "Automobile Engineering": "automobile engineering",
            "Backend Development": "backend development",
            "Big Data": "big data",
            "Bioinformatics": "bioinformatics",
            "Biology": "biology",
            "Biotechnology Engineering": "biotech",
            "Blogging": "blogging",
            "Brand Management": "brand management",
            "CAD Design": "cad design",
            "Campus Ambassador": "campus ambassador",
            "Chartered Accountancy (CA)": "chartered accountancy (ca)",
            "Chemical Engineering": "chemical",
            "Chemistry": "chemistry",
            "Cinematography": "cinematography",
            "Civil Engineering": "civil",
            "Client Services": "client servicing",
            "Cloud Computing": "cloud computing",
            "Commerce": "commerce",
            "Company Secretary (CS)": "company secretary (cs)",
            "Computer Vision": "computer vision",
            "Content Writing": "content writing",
            "Copywriting": "copywriting",
            "Creative Writing": "creative writing",
            "Custom Service": "customer service",
            "Cyber Security": "cyber security",
            "Data Entry": "data entry",
            "Data Science": "data science",
            "Database Building": "database building",
            "Design": "design",
            "Digital Marketing": "digital marketing",
            "Editorial": "editorial",
            "Electrical Engineering": "electrical",
            "Electronics Engineering": "electronics",
            "Embedded Systems": "embedded systems",
            "Energy Science & Engineering": "energy science and engineering",
            "Engineering": "engineering",
            "Engineering Design": "engineering design",
            "Engineering Physics": "Engineering Physics",
            "Environmental Sciences": "environmental sciences",
            "Event Management": "event management",
            "Facebook Marketing": "facebook marketing",
            "Fashion Design": "fashion design",
            "Film Making": "film making",
            "Finance": "finance",
            "Front End Development": "front end development",
            "Full Stack Development": "full stack development",
            "Fundraising": "fundraising",
            "Game Development": "game development",
            "General Management": "general management",
            "Government": "government",
            "Graphic Design": "graphic design",
            "Hospitability": "hospitability",
            "Hotel Management": "hotel management",
            "Human Resources (HR)": "hr",
            "Humanities": "humanities",
            "Image Processing": "image processing",
            "Industrial & Production Engineering": "industrial and production engineering",
            "Industrial Design": "industrial design",
            "Information Technology": "information technology",
            "Instrumentation & Control Engineering": "instrumentation and control engineering",
            "Interior Design": "interior design",
            "Internt of Things (IoT)": "internet of things (iot)",
            "iOS App Development": "ios",
            "Java Development": "java development",
            "Javascript Development": "javascript development",
            "Journalism": "journalism",
            "Law": "law",
            "Legal Research": "legal research",
            "Machine Learning": "machine learning",
            "Magento Development": "magento development",
            "Manufacturing Engineering": "manufacturing engineering",
            "Market/Business Research": "market/business research",
            "Marketing": "marketing",
            "Material Science": "material science",
            "Mathematics": "mathematics",
            "MBA": "mba",
            "Mechanical Engineering": "mechanical",
            "Mechatronics": "mechatronics",
            "Media": "media",
            "Medicine": "medicine",
            "Merchandise Design": "merchandise design",
            "Mobile App Development": "mobile app development",
            "Motion Graphics": "motion graphics",
            "Naval Architecture and Ocean Engineering": "naval and ocean",
            "Network Engineering": "network engineering",
            "ngo": "ngo",
            "Node.js Development": "node.js development",
            "Operations": "operations",
            "Pharmaceutical": "pharmaceutical",
            "Photography": "photography",
            "PHP Development": "php development",
            "Physics": "physics",
            "Political/Economics/Policy Research": "political/economics/policy research",
            "Public Relations (PR)": "pr",
            "Product Management": "product",
            "Programming": "programming",
            "Psychology": "psychology",
            "Python/Django Development": "python/django",
            "Recruitment": "recruitment",
            "Robotics": "robotics",
            "Ruby on Rails": "ruby on rails",
            "Sales": "sales",
            "Science": "science",
            "Search Engine Optimization (SEO)": "search engine optimization (seo)",
            "Social Media Marketing": "social media marketing",
            "Social Work": "social work",
            "Software Development": "software development",
            "Software Testing": "software testing",
            "Statistics": "statistics",
            "Strategy": "strategy",
            "Supply Chain Management (SCM)": "supply chain management",
            "Talent Acquisition": "talent acquisition",
            "Teaching": "teaching",
            "Telecalling": "telecalling",
            "Travel & Tourism": "travel and tourism",
            "UI/UX Design": "ui/ux",
            "Video Making/Editing": "video making/editing",
            "Videography": "videography",
            "Volunteering": "volunteering",
            "Web Development": "web development",
            "Wordpress Development": "wordpress development",
        }
    
    def _init_driver(self):
        """Initialize Selenium WebDriver"""
        chrome_options = Options()
        if self.headless:
            chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-blink-features=AutomationControlled")
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)
        
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        
        return driver
    
    def generate_url(self, query_options: Dict) -> str:
        """
        Generate Internshala URL based on query options
        
        Args:
            query_options: Dictionary containing search parameters
                {
                    "jobs": List[str] - Job titles/categories
                    "locations": List[str] - Locations
                    "work_from_home": bool - Filter for WFH
                    "max_duration": int - Maximum internship duration in months
                    "start_date": str - Start date in format "DD-MM-YYYY"
                    "job_offer": bool - Filter for PPO (Pre-Placement Offer)
                }
        
        Returns:
            str: Generated URL
        """
        pre_url = "https://internshala.com/internships/"
        
        # Build job parameters
        jobs = ""
        if "jobs" in query_options and query_options["jobs"]:
            for job in query_options["jobs"]:
                if job in self.job_mapping:
                    jobs += self.job_mapping[job] + ","
                else:
                    # Try to find closest match
                    for key, value in self.job_mapping.items():
                        if job.lower() in key.lower() or key.lower() in job.lower():
                            jobs += value + ","
                            break
                    else:
                        jobs += job.lower().replace(" ", "-") + ","
        
        # Remove trailing comma
        jobs = jobs.rstrip(",")
        
        # Build URL
        if query_options.get("work_from_home", False):
            pre_url += "work-from-home-"
            url = pre_url + jobs + "-jobs"
        else:
            url = pre_url + jobs + "-internship"
        
        # Add locations
        if "locations" in query_options and query_options["locations"]:
            url += "-in-"
            for location in query_options["locations"]:
                url += location.lower().replace(" ", "-") + ","
            url = url.rstrip(",")
        
        url += "/"
        
        # Add duration filter
        if "max_duration" in query_options:
            url += "duration-" + str(query_options["max_duration"]) + "/"
        
        # Add start date filter
        if "start_date" in query_options:
            date_clean = query_options["start_date"].replace("-", "")
            url += "start_date-" + date_clean + "/"
        
        # Add PPO filter
        if query_options.get("job_offer", False):
            url += "ppo-true/"
        
        return url
    
    def scrape_jobs(self, query_options: Dict, max_results: int = 20) -> List[Dict]:
        """
        Scrape job listings from Internshala
        
        Args:
            query_options: Search parameters (dictionary)
            max_results: Maximum number of results to return
        
        Returns:
            List[Dict]: List of job listings
        """
        url = self.generate_url(query_options)
        print(f"🌐 Scraping URL: {url}")
        
        driver = None
        try:
            driver = self._init_driver()
            driver.get(url)
            
            # Wait for page to load
            time.sleep(5)
            
            # Get page source
            page_source = driver.page_source
            soup = BeautifulSoup(page_source, 'html.parser')
            
            # Save for debugging
            with open("debug_current_page.html", "w", encoding="utf-8") as f:
                f.write(page_source)
            print("💾 Saved page to debug_current_page.html")
            
            # Try to find job containers using updated selectors
            jobs = []
            
            # METHOD 1: Look for job title links with class 'job-title-href'
            print("🔍 Looking for job-title-href links...")
            job_links = soup.find_all('a', class_='job-title-href')
            
            if not job_links:
                # METHOD 2: Look for any links with internship detail
                print("🔍 Looking for internship detail links...")
                job_links = soup.find_all('a', href=lambda href: href and '/internship/detail/' in href)
            
            print(f"Found {len(job_links)} potential job links")
            
            for link in job_links[:max_results]:
                try:
                    # Extract title
                    title = link.get_text(strip=True) or "N/A"
                    
                    # Extract link
                    href = link.get('href', '')
                    job_link = self.base_url + href if href.startswith('/') else href
                    
                    # Find parent container for additional info
                    container = link.find_parent(['div', 'section', 'article'])
                    
                    # Extract company
                    company = "N/A"
                    if container:
                        company_elem = container.find(class_=lambda c: c and 'company' in str(c).lower())
                        if company_elem:
                            company = company_elem.get_text(strip=True)
                    
                    # Extract location
                    location = "N/A"
                    if container:
                        location_elem = container.find(class_=lambda c: c and 'location' in str(c).lower())
                        if location_elem:
                            location = location_elem.get_text(strip=True)
                    
                    # Extract stipend
                    stipend = "N/A"
                    if container:
                        for elem in container.find_all(text=True):
                            text = str(elem).strip()
                            if '₹' in text:
                                stipend = text
                                break
                    
                    job = {
                        "title": title,
                        "link": job_link,
                        "company": company,
                        "location": location,
                        "start_date": "Immediately",
                        "apply_by": "N/A",
                        "stipend": stipend,
                        "duration": "N/A",
                        "source": "Internshala",
                        "query_options": query_options
                    }
                    
                    jobs.append(job)
                    print(f"✅ Found: {title}")
                    
                except Exception as e:
                    print(f"⚠️ Error parsing job: {e}")
                    continue
            
            print(f"✅ Total jobs found: {len(jobs)}")
            return jobs
            
        except Exception as e:
            print(f"❌ Error scraping Internshala: {e}")
            import traceback
            traceback.print_exc()
            return []
        finally:
            if driver:
                driver.quit()
    
    def search_by_career(self, career_name: str, locations: List[str] = None, 
                        max_results: int = 10) -> List[Dict]:
        """
        Search jobs by career name
        
        Args:
            career_name: Career/job title to search for
            locations: Optional list of locations to filter by
            max_results: Maximum number of results
        
        Returns:
            List[Dict]: Job listings
        """
        query_options = {
            "jobs": [career_name],
            "locations": locations or [],
            "work_from_home": False,
            "max_duration": 6,
            "start_date": self._get_tomorrow_date(),
            "job_offer": False
        }
        
        return self.scrape_jobs(query_options, max_results)
    
    def _get_tomorrow_date(self) -> str:
        """Get tomorrow's date in DD-MM-YYYY format"""
        from datetime import datetime, timedelta
        tomorrow = datetime.now() + timedelta(days=1)
        return tomorrow.strftime("%d-%m-%Y")
    
    def search_by_skills(self, skills: List[str], locations: List[str] = None,
                        max_results: int = 15) -> List[Dict]:
        """
        Search jobs based on skills
        
        Args:
            skills: List of skills to search for
            locations: Optional list of locations
            max_results: Maximum number of results
        
        Returns:
            List[Dict]: Job listings
        """
        # Map skills to job categories
        job_categories = []
        for skill in skills:
            # Try to find matching job category
            for job, url_param in self.job_mapping.items():
                if any(keyword in job.lower() for keyword in [skill.lower(), skill.lower().split()[0]]):
                    job_categories.append(job)
                    break
            else:
                # Add skill as-is if no match found
                job_categories.append(skill)
        
        # Remove duplicates
        job_categories = list(set(job_categories))
        
        query_options = {
            "jobs": job_categories[:3],  # Limit to 3 categories
            "locations": locations or [],
            "work_from_home": False,
            "max_duration": 6,
            "start_date": self._get_tomorrow_date(),
            "job_offer": False
        }
        
        return self.scrape_jobs(query_options, max_results)


class JobScraperManager:
    """Manager for job scraping operations"""
    
    def __init__(self):
        self.scraper = InternshalaScraper()
        self.cache = {}  # Simple cache to avoid repeated requests
        self.cache_duration = 3600  # 1 hour cache duration
        self.last_cache_time = {}
    
    def get_jobs_for_career(self, career_name: str, user_skills: List[str] = None,
                           user_location: str = None, max_results: int = 10) -> List[Dict]:
        """
        Get job listings for a specific career
        
        Args:
            career_name: Career to search jobs for
            user_skills: User's skills for better matching
            user_location: User's preferred location
            max_results: Maximum results to return
        
        Returns:
            List[Dict]: Job listings
        """
        cache_key = f"{career_name}_{user_location}"
        
        # Check cache
        if cache_key in self.cache:
            cache_time = self.last_cache_time.get(cache_key, 0)
            if time.time() - cache_time < self.cache_duration:
                print(f"📂 Using cached results for {career_name}")
                return self.cache[cache_key]
        
        print(f"🔍 Searching jobs for: {career_name}")
        
        locations = [user_location] if user_location else None
        
        # First try searching by career name
        jobs = self.scraper.search_by_career(career_name, locations, max_results)
        
        # If no results found, try searching by skills
        if not jobs and user_skills:
            print(f"⚠️ No direct matches for '{career_name}'. Searching by skills...")
            jobs = self.scraper.search_by_skills(user_skills, locations, max_results)
        
        # Cache results
        self.cache[cache_key] = jobs
        self.last_cache_time[cache_key] = time.time()
        
        return jobs
    
    def format_jobs_for_display(self, jobs: List[Dict]) -> str:
        """
        Format job listings for display in UI
        
        Args:
            jobs: List of job dictionaries
        
        Returns:
            str: Formatted HTML/markdown string
        """
        if not jobs:
            return "No job listings found. Try different search criteria."
        
        formatted = "## 💼 Latest Job Listings\n\n"
        
        for i, job in enumerate(jobs[:5], 1):  # Show top 5
            formatted += f"### {i}. {job['title']}\n"
            formatted += f"**Company:** {job.get('company', 'N/A')}\n"
            formatted += f"**Location:** {job['location']}\n"
            formatted += f"**Stipend:** {job['stipend']}\n"
            formatted += f"**Duration:** {job.get('duration', 'N/A')}\n"
            formatted += f"**Start Date:** {job['start_date']}\n"
            formatted += f"**Apply By:** {job['apply_by']}\n"
            formatted += f"[🔗 Apply Here]({job['link']})\n\n"
            formatted += "---\n\n"
        
        if len(jobs) > 5:
            formatted += f"*Showing 5 of {len(jobs)} listings*\n"
        
        return formatted


# Singleton instance
_job_scraper_manager = None

def get_job_scraper_manager():
    """Get singleton JobScraperManager instance"""
    global _job_scraper_manager
    if _job_scraper_manager is None:
        _job_scraper_manager = JobScraperManager()
    return _job_scraper_manager