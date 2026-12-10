import slugify from 'limax';

export type PersonLink = {
  label: string;
  href: string;
  icon: string;
};

export type Person = {
  name: string;
  title: string;
  description?: string;
  /** Photo path; defaults to the matching file in src/assets/images/people (see photoFor). */
  image?: string;
  links?: PersonLink[];
};

export type PeopleCategory = {
  title: string;
  description: string;
  icon: string;
  members: Person[];
};

type PersonSeed = Omit<Person, 'links'> & {
  scholarHref?: string;
  linkedinHref?: string;
  links?: PersonLink[];
};

const scholarLink = (href: string): PersonLink => ({
  label: 'Scholar',
  href,
  icon: 'tabler:school',
});

const linkedinLink = (href: string): PersonLink => ({
  label: 'LinkedIn',
  href,
  icon: 'tabler:brand-linkedin',
});

// A photo saved as src/assets/images/people/<name-slug>.jpg (e.g. "Laura C. Diaz-Delgado" -> laura-c-diaz-delgado.jpg)
// is picked up automatically; people without one show their initials.
const peoplePhotos = import.meta.glob('~/assets/images/people/*.jpg');
const photoFor = (name: string) => {
  const file = `people/${slugify(name)}.jpg`;
  return `/src/assets/images/${file}` in peoplePhotos ? `~/assets/images/${file}` : undefined;
};

// Only real profiles get a button; people without one simply show no links.
const buildPerson = ({ scholarHref, linkedinHref, links = [], ...person }: PersonSeed): Person => ({
  image: photoFor(person.name),
  ...person,
  links: [
    ...(scholarHref ? [scholarLink(scholarHref)] : []),
    ...(linkedinHref ? [linkedinLink(linkedinHref)] : []),
    ...links,
  ],
});

export const principalInvestigator: Person & { interests: string[]; image: string } = {
  ...buildPerson({
    name: 'Professor Henry Arguello Fuentes',
    title:
      'Principal Investigator | Ph.D. in Electrical and Computer Engineering | Associate Professor, Universidad Industrial de Santander',
    description:
      'Professor Henry Arguello leads the HDSP Group, focusing on high-dimensional signal processing, compressed sensing, and computational imaging.',
    scholarHref: 'https://scholar.google.com/citations?user=R7gjbGIAAAAJ&hl=en',
    linkedinHref: 'https://www.linkedin.com/in/henry-arguello-2905929/',
  }),
  image: '~/assets/images/prof-henry-arguello.jpeg',
  interests: [
    'Statistical signal processing',
    'Super-resolution',
    'Inverse problems',
    'Optical imaging',
    'Video processing',
    'Hyperspectral imaging',
    'Compressive sensing',
  ],
};

// Category titles are referenced by the stats in src/pages/people.astro.
export const peopleCategories: PeopleCategory[] = [
  {
    title: 'Professors',
    description: 'Faculty members contributing to the academic and scientific leadership of the group.',
    icon: 'tabler:chalkboard',
    members: [
      buildPerson({
        name: 'Hans Garcia',
        title: 'Ph.D. Professor',
        scholarHref: 'https://scholar.google.com/citations?user=Y_hfNeIAAAAJ&hl=es&oi=ao',
        linkedinHref: 'https://www.linkedin.com/in/hans-garcia-/',
      }),
    ],
  },
  {
    title: 'Postdoctoral Researchers',
    description: 'Postdoctoral researchers strengthening HDSP research lines and projects.',
    icon: 'tabler:certificate',
    members: [buildPerson({ name: 'Stephen Pansino', title: 'Ph.D. in Geophysics and Geology' })],
  },
  {
    title: 'Doctoral Students',
    description: 'Ph.D. researchers advancing core HDSP research lines and multidisciplinary projects.',
    icon: 'tabler:microscope',
    members: [
      buildPerson({
        name: 'Paul Goyes',
        title: 'Ph.D. candidate in Computer Science',
        scholarHref: 'https://scholar.google.com/citations?user=xrnAAhwAAAAJ&hl=es&oi=ao',
        linkedinHref: 'https://www.linkedin.com/in/paul-goyes-0212b810/',
      }),
      buildPerson({
        name: 'Jhon Lopez',
        title: 'Ph.D. candidate in Computer Science',
        scholarHref: 'https://scholar.google.com/citations?user=d1QOBbYAAAAJ&hl=es&oi=ao',
        linkedinHref: 'https://www.linkedin.com/in/jhon-lopez-cs/',
      }),
      buildPerson({
        name: 'Kevin Arias',
        title: 'Ph.D. candidate in Computer Science',
        scholarHref: 'https://scholar.google.com/citations?hl=es&user=xna9azgAAAAJ',
        linkedinHref: 'https://www.linkedin.com/in/kevin-ademir-arias-rojas-436592203/',
      }),
      buildPerson({
        name: 'Emmanuel Martinez',
        title: 'Ph.D. candidate in Computer Science',
        scholarHref: 'https://scholar.google.com/citations?hl=es&user=2cuVkZMAAAAJ',
        linkedinHref: 'https://www.linkedin.com/in/emmanuel-mart%C3%ADnez-77391216b/',
      }),
      buildPerson({
        name: 'Leon Suarez',
        title: 'Ph.D. candidate in Computer Science',
        scholarHref: 'https://scholar.google.com/citations?hl=es&user=FAT4XIUAAAAJ',
        linkedinHref: 'https://www.linkedin.com/in/leon-suarez24/',
      }),
      buildPerson({
        name: 'Javier Torres',
        title: 'Ph.D. candidate in Computer Science',
        scholarHref: 'https://scholar.google.com/citations?user=wVkX0BAAAAAJ&hl=es&oi=ao',
        linkedinHref: 'https://www.linkedin.com/in/javier-torres-b2244a222/',
      }),
      buildPerson({
        name: 'Juan Carlos Vega',
        title: 'Ph.D. student in Computer Science',
        linkedinHref: 'https://www.linkedin.com/in/juan-carlos-vega-bb3894277/',
      }),
      buildPerson({ name: 'Diego Reyes', title: 'Ph.D. student in Computer Science' }),
      buildPerson({
        name: 'Sergio Urrea',
        title: 'Ph.D. candidate in Electronic Engineering',
        scholarHref: 'https://scholar.google.com/citations?hl=es&user=AJziGNMAAAAJ',
        linkedinHref: 'https://www.linkedin.com/in/sergioaurrea/',
      }),
      buildPerson({
        name: 'Pablo Gomez',
        title: 'Ph.D. candidate in Electronic Engineering',
        scholarHref: 'https://scholar.google.com/citations?hl=es&user=t7WlM0QAAAAJ',
        linkedinHref: 'https://www.linkedin.com/in/pablo-gomez-a0771a242/',
      }),
      buildPerson({
        name: 'Roman Jacome',
        title: 'Ph.D. candidate in Electronic Engineering',
        scholarHref: 'https://scholar.google.com/citations?hl=es&user=n3cPHTMAAAAJ',
        linkedinHref: 'https://www.linkedin.com/in/roman-alejandro-j%C3%A1come-carrascal-9ab1b71aa/',
      }),
      buildPerson({
        name: 'Karen Fonseca',
        title: 'Ph.D. candidate in Electronic Engineering',
        scholarHref: 'https://scholar.google.com/citations?user=KQCZTqAAAAAJ&hl=en',
        linkedinHref: 'https://www.linkedin.com/in/karen--fonseca/',
      }),
      buildPerson({ name: 'Harold Rodriguez', title: 'Ph.D. candidate in Electronic Engineering' }),
      buildPerson({ name: 'Maria Bravo', title: 'Ph.D. candidate in Electronic Engineering' }),
      buildPerson({ name: 'Camilo Santos', title: 'Ph.D. candidate in Electronic Engineering' }),
      buildPerson({
        name: 'Sebastian Ardila',
        title: 'Ph.D. student in Electronic Engineering',
        scholarHref: 'https://scholar.google.com/citations?hl=es&user=1YJfjKgAAAAJ',
        linkedinHref: 'https://www.linkedin.com/in/sebastian-ardila-leal-702581274/',
      }),
    ],
  },
  {
    title: 'Master Students',
    description: 'Graduate students exploring applications across mathematics, electronics, and geophysics.',
    icon: 'tabler:atom-2',
    members: [
      buildPerson({ name: 'Santiago Delgado', title: 'M.Sc. student in Mathematics' }),
      buildPerson({ name: 'Daniela Quintero', title: 'M.Sc. student in Geophysics' }),
      buildPerson({ name: 'Rafael Suarez', title: 'M.Sc. student in Electronic Engineering' }),
      buildPerson({ name: 'Joseph Trigos', title: 'M.Sc. student in Electronic Engineering' }),
      buildPerson({ name: 'Edward Silva', title: 'M.Sc. student in Electronic Engineering' }),
      buildPerson({ name: 'Josman Rico', title: 'M.Sc. student in Electronic Engineering' }),
    ],
  },
  {
    title: 'Undergraduate Thesis Students',
    description: 'Undergraduate students developing their final degree project within HDSP.',
    icon: 'tabler:file-certificate',
    members: [
      buildPerson({
        name: 'Laura C. Diaz-Delgado',
        title: 'Computer Science Engineering · 10th semester',
        scholarHref: 'https://scholar.google.com/citations?user=jAfnVpoAAAAJ&hl=en',
        linkedinHref: 'https://www.linkedin.com/in/laura-c-diaz-delgado-689a55209/',
      }),
      buildPerson({ name: 'Julio Gutierrez', title: 'Computer Science Engineering · 10th semester' }),
      buildPerson({ name: 'Nohelia Agudelo', title: 'Electronic Engineering · 10th semester' }),
      buildPerson({ name: 'Javier Quiroga', title: 'Electronic Engineering · 10th semester' }),
      buildPerson({ name: 'Santiago Rodriguez', title: 'Electronic Engineering · 10th semester' }),
      buildPerson({ name: 'Deisy Camacho', title: 'Mathematics · 10th semester' }),
      buildPerson({ name: 'Lamar Rivera', title: 'Physics · 10th semester' }),
    ],
  },
  {
    title: 'Research Seedbed',
    description:
      'Undergraduate students in the HDSP research seedbed (semillero), training in research through workshops, tutoring, and projects.',
    icon: 'tabler:plant-2',
    members: [
      buildPerson({ name: 'Daniel Diaz', title: 'Electronic Engineering · 9th semester' }),
      buildPerson({ name: 'Neiber Soto', title: 'Computer Science Engineering · 9th semester' }),
      buildPerson({ name: 'Santiago Ardila', title: 'Computer Science Engineering · 8th semester' }),
      buildPerson({ name: 'Felipe Vargas', title: 'Computer Science Engineering · 8th semester' }),
      buildPerson({ name: 'Juan Diego Cardenas', title: 'Computer Science Engineering · 8th semester' }),
      buildPerson({ name: 'Camilo Herrera', title: 'Computer Science Engineering · 8th semester' }),
      buildPerson({ name: 'Emanuel Navas', title: 'Computer Science Engineering · 8th semester' }),
      buildPerson({ name: 'Joseph Rodriguez', title: 'Computer Science Engineering · 8th semester' }),
      buildPerson({ name: 'Ernesto Vasquez', title: 'Electronic Engineering · 6th semester' }),
      buildPerson({ name: 'Juan Ribero', title: 'Computer Science Engineering · 6th semester' }),
      buildPerson({ name: 'Fabian Remolina', title: 'Computer Science Engineering · 6th semester' }),
      buildPerson({ name: 'Joseph Sanchez', title: 'Computer Science Engineering · 6th semester' }),
      buildPerson({ name: 'Luis Rueda', title: 'Computer Science Engineering · 6th semester' }),
      buildPerson({ name: 'Andres Gomez', title: 'Computer Science Engineering · 6th semester' }),
    ],
  },
  {
    title: 'Professionals',
    description: "Professionals who support the group's research projects across engineering and geosciences.",
    icon: 'tabler:briefcase',
    members: [
      buildPerson({ name: 'Paula Arguello', title: 'Ph.D. student in Computer Science' }),
      buildPerson({ name: 'Romario Gualdron', title: 'Ph.D. student in Computer Science Engineering' }),
      buildPerson({
        name: 'Ana Mantilla',
        title: 'M.Sc. in Geophysics',
        scholarHref: 'https://scholar.google.com/citations?hl=es&user=y_kOylMAAAAJ',
        linkedinHref: 'https://www.linkedin.com/in/ana-gabriela-mantilla-24377a21a/',
      }),
      buildPerson({ name: 'Ofelia Villarreal', title: 'M.Sc. in Electronic Engineering' }),
      buildPerson({ name: 'Juan Espinoza', title: 'M.Sc. in Electronic Engineering' }),
      buildPerson({ name: 'Jose Barrios', title: 'Electronic Engineer' }),
      buildPerson({ name: 'Carlos Mogollon', title: 'Electronic Engineer' }),
      buildPerson({ name: 'Cristina Lizcano', title: 'Geologist' }),
      buildPerson({ name: 'Adrian Perez', title: 'Geologist' }),
      buildPerson({ name: 'Paula Bohorquez', title: 'Geologist' }),
      buildPerson({ name: 'Jaffet Arroyo', title: 'Geologist' }),
      buildPerson({ name: 'Juliana Pino', title: 'Geologist' }),
    ],
  },
  {
    title: 'Administrative Staff',
    description: "Management support that sustains the group's projects and operations.",
    icon: 'tabler:clipboard-list',
    members: [
      buildPerson({ name: 'Ana Gutierrez', title: "Master's in Project Management" }),
      buildPerson({ name: 'Marcela Rincon', title: 'Industrial Engineer | Specialist in Strategic Management' }),
    ],
  },
  {
    title: 'Collaborators',
    description: 'Researchers and academic partners linked to HDSP projects and scientific exchange.',
    icon: 'tabler:world',
    members: [
      buildPerson({ name: 'Said Pertuz', title: 'Ph.D. | Professor, UIS' }),
      buildPerson({ name: 'Sergio Castillo', title: 'Ph.D. | Professor, UIS' }),
      buildPerson({ name: 'Hoover Rueda', title: 'Ph.D. | Professor, UIS' }),
      buildPerson({ name: 'Laura Galvis', title: 'Ph.D. | Professor, UIS' }),
      buildPerson({ name: 'Luis Gonzalez', title: 'M.Sc. | Professor, UIS' }),
    ],
  },
  {
    title: 'Alumni',
    description: 'Former HDSP members now working in academia and industry around the world.',
    icon: 'tabler:school',
    members: [
      buildPerson({ name: 'Tatiana Gelvez', title: 'Ph.D. | Associate Professor, IMT Mines Saint-Étienne, France' }),
      buildPerson({ name: 'Jorge Bacca', title: 'Ph.D. | Professor, UIS' }),
      buildPerson({ name: 'Edson Mojica', title: 'Professor, UIS' }),
      buildPerson({ name: 'Claudia Correa', title: 'Adjunct Professor, UIS' }),
      buildPerson({ name: 'Jonathan Monsalve', title: 'Research Professor, UDI' }),
      buildPerson({ name: 'Crisostomo Barajas', title: 'Research Professor, UDI' }),
      buildPerson({ name: 'Carlos Hinojosa', title: 'Postdoctoral Researcher, KAUST' }),
      buildPerson({ name: 'Karen Sanchez', title: 'Postdoctoral Researcher, KAUST' }),
      buildPerson({ name: 'Kareth Leon', title: 'Postdoctoral Researcher, ONERA' }),
      buildPerson({ name: 'Miguel Marquez', title: 'Postdoctoral Researcher, INRS' }),
      buildPerson({ name: 'Nelson Diaz', title: 'Postdoctoral Researcher, USM, Chile' }),
      buildPerson({ name: 'Edwin Vargas', title: 'Postdoctoral Researcher, Simula Research Laboratory, Norway' }),
      buildPerson({ name: 'Alejandra Hernandez', title: 'Geoscientist, PetroStrat, United Kingdom' }),
      buildPerson({ name: 'Ariolfo Camacho', title: 'AGROSAVIA' }),
    ],
  },
];
